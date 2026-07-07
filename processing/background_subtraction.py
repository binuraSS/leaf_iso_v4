"""
Traditional background subtraction methods as fallback when SAM fails
"""

import cv2
import numpy as np
from utils.logger import get_logger

logger = get_logger()

def background_subtraction_fallback(img, method='combined'):
    """
    Use traditional methods to extract foreground when SAM fails
    
    Methods:
    - 'edge': Edge-based segmentation
    - 'grabcut': GrabCut segmentation
    - 'combined': Try multiple and pick best
    """
    if method == 'edge':
        return edge_based_segmentation(img)
    elif method == 'grabcut':
        return grabcut_segmentation(img)
    elif method == 'combined':
        return combined_segmentation(img)
    else:
        logger.warning(f"Unknown fallback method: {method}, using edge-based")
        return edge_based_segmentation(img)

def edge_based_segmentation(img):
    """
    Use edge detection and contour finding for segmentation
    """
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, 30, 100)
        
        # Dilate to close gaps
        kernel = np.ones((5, 5), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=2)
        edges = cv2.erode(edges, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            logger.warning("No contours found in edge-based segmentation")
            return None, None
        
        # Filter contours by size
        img_area = img.shape[0] * img.shape[1]
        valid_contours = [c for c in contours if cv2.contourArea(c) > img_area * 0.01]
        
        if not valid_contours:
            # If no large contours, use the largest anyway
            valid_contours = [max(contours, key=cv2.contourArea)]
        
        # Combine all valid contours
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        for contour in valid_contours:
            cv2.drawContours(mask, [contour], -1, 255, -1)
        
        # Fill holes
        contours_holes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours_holes:
            cv2.fillPoly(mask, [contour], 255)
        
        # Apply mask
        isolated = cv2.bitwise_and(img, img, mask=mask)
        
        logger.info(f"Edge-based segmentation found {len(valid_contours)} contours")
        return isolated, mask
        
    except Exception as e:
        logger.error(f"Edge-based segmentation failed: {e}")
        return None, None

def grabcut_segmentation(img, iterations=5):
    """
    Use GrabCut for foreground extraction
    """
    try:
        h, w = img.shape[:2]
        
        # Initialize mask with rectangle covering center of image
        mask = np.zeros((h, w), np.uint8)
        
        # Define rectangle: center 60% of image
        margin_x = int(w * 0.2)
        margin_y = int(h * 0.2)
        rect = (margin_x, margin_y, w - 2*margin_x, h - 2*margin_y)
        
        # Initialize background/foreground models
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        
        # Apply GrabCut
        cv2.grabCut(img, mask, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)
        
        # Create mask: 0 and 2 are background, 1 and 3 are foreground
        mask_final = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8') * 255
        
        # Clean up mask
        kernel = np.ones((5, 5), np.uint8)
        mask_final = cv2.morphologyEx(mask_final, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask_final = cv2.morphologyEx(mask_final, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Apply mask
        isolated = cv2.bitwise_and(img, img, mask=mask_final)
        
        logger.info(f"GrabCut segmentation completed with {iterations} iterations")
        return isolated, mask_final
        
    except Exception as e:
        logger.error(f"GrabCut segmentation failed: {e}")
        return None, None

def combined_segmentation(img):
    """
    Try multiple methods and pick the best result
    """
    results = []
    
    # Try edge-based
    logger.debug("Trying edge-based segmentation...")
    edge_result, edge_mask = edge_based_segmentation(img)
    if edge_result is not None:
        edge_score = evaluate_segmentation(edge_result, edge_mask)
        results.append({
            'method': 'edge',
            'result': edge_result,
            'mask': edge_mask,
            'score': edge_score
        })
    
    # Try GrabCut
    logger.debug("Trying GrabCut segmentation...")
    grabcut_result, grabcut_mask = grabcut_segmentation(img)
    if grabcut_result is not None:
        grabcut_score = evaluate_segmentation(grabcut_result, grabcut_mask)
        results.append({
            'method': 'grabcut',
            'result': grabcut_result,
            'mask': grabcut_mask,
            'score': grabcut_score
        })
    
    if not results:
        logger.warning("All fallback methods failed")
        return None, None
    
    # Pick the best result
    best = max(results, key=lambda x: x['score'])
    logger.info(f"Selected best fallback method: {best['method']} (score: {best['score']:.3f})")
    
    return best['result'], best['mask']

def evaluate_segmentation(result, mask):
    """
    Evaluate quality of segmentation result
    """
    if result is None or mask is None:
        return 0
    
    # Check mask area
    mask_area = np.sum(mask == 255)
    total_area = mask.shape[0] * mask.shape[1]
    
    if mask_area < total_area * 0.01:
        return 0  # Too small
    
    # Check coherence
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    
    largest = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)
    coherence = mask_area / hull_area if hull_area > 0 else 0
    
    # Check color variety
    color_variance = np.var(result, axis=(0, 1)).mean()
    
    # Combined score
    area_score = min(mask_area / (total_area * 0.2), 1.0)
    color_score = min(color_variance / 500, 1.0)
    
    return area_score * 0.4 + coherence * 0.4 + color_score * 0.2

def try_sam_with_fallback(img, sam_model, enhanced_img, best_box, img_w, img_h, screen_center):
    """
    Try SAM first, fallback to traditional methods if it fails
    """
    from processing.mask_extractor import extract_leaf_mask
    
    # Try SAM first
    try:
        if best_box is not None:
            sam_results = sam_model.predict(source=enhanced_img, bboxes=[best_box], imgsz=1024, verbose=False)[0]
        else:
            sam_results = sam_model.predict(source=enhanced_img, imgsz=1024, verbose=False)[0]
        
        if sam_results.masks is not None:
            mask_data = sam_results.masks.data
            mask_resized, score = extract_leaf_mask(mask_data, img_w, img_h, screen_center)
            
            if mask_resized is not None:
                # Check if mask is valid
                mask_area = np.sum(mask_resized == 255)
                if mask_area > img_w * img_h * 0.01:
                    logger.info(f"SAM succeeded with mask area: {mask_area}")
                    return mask_resized, True
    
    except Exception as e:
        logger.warning(f"SAM failed: {e}")
    
    # SAM failed, use fallback
    logger.warning("SAM failed or produced poor results, using fallback...")
    fallback_result, fallback_mask = background_subtraction_fallback(img)
    
    if fallback_mask is not None:
        logger.info("Fallback succeeded")
        return fallback_mask, False
    
    # Ultimate fallback: center region
    logger.warning("All methods failed, using center region fallback")
    fallback_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    center_h, center_w = img_h // 3, img_w // 3
    fallback_mask[center_h:2*center_h, center_w:2*center_w] = 255
    return fallback_mask, False
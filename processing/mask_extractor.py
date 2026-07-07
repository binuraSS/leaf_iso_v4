"""
Mask extraction with multi-threshold selection and refinement
"""

import cv2
import numpy as np
from utils.logger import get_logger
from processing.mask_refinement import refine_mask, detect_and_fix_fragmentation
import torch

logger = get_logger()

def extract_leaf_mask(mask_data, img_w, img_h, screen_center):
    """
    Robust mask extraction with multi-threshold selection
    Now uses multiple thresholds and picks the best mask
    """
    # Check if mask_data is None or empty
    if mask_data is None:
        logger.warning("No mask data provided (None)")
        return None, None
    
    # Check if it's a list or tensor and get length safely
    try:
        if hasattr(mask_data, '__len__'):
            mask_count = len(mask_data)
        else:
            mask_count = 1
    except:
        mask_count = 0
    
    if mask_count == 0:
        logger.warning("No mask data provided (empty)")
        return None, None
    
    logger.info(f"Processing {mask_count} mask(s) with multi-threshold selection")
    
    try:
        best_mask = None
        best_score = -1
        all_valid_masks = []
        img_area = img_h * img_w
        
        # Handle both list and single tensor
        if hasattr(mask_data, '__iter__') and not isinstance(mask_data, str):
            masks_to_process = mask_data
        else:
            masks_to_process = [mask_data]
        
        # Try multiple thresholds - more comprehensive range
        thresholds = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
        
        for idx, mask_tensor in enumerate(masks_to_process):
            try:
                # Convert to numpy safely
                if hasattr(mask_tensor, 'cpu'):
                    mask_np = mask_tensor.cpu().numpy()
                else:
                    mask_np = np.array(mask_tensor)
                
                # Skip if mask is empty or has invalid shape
                if mask_np is None or mask_np.size == 0:
                    continue
                
                # Try each threshold
                for threshold in thresholds:
                    try:
                        uint8_mask = (mask_np > threshold).astype(np.uint8) * 255
                        
                        # Skip if mask is all zeros
                        if np.sum(uint8_mask) == 0:
                            continue
                        
                        # Resize safely
                        mask_resized = cv2.resize(uint8_mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST)
                        
                        # Calculate mask metrics
                        mask_area = np.sum(mask_resized == 255)
                        
                        # Skip if too small (less than 1% of image)
                        if mask_area < img_area * 0.01:
                            continue
                        
                        # Check coherence (not fragmented)
                        contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if not contours:
                            continue
                        
                        # Get largest contour
                        largest_contour = max(contours, key=cv2.contourArea)
                        largest_area = cv2.contourArea(largest_contour)
                        
                        # Coherence score
                        coherence_score = largest_area / mask_area if mask_area > 0 else 0
                        
                        # More lenient coherence threshold to catch more masks
                        # but we'll score them appropriately
                        if coherence_score < 0.3:
                            continue  # Too fragmented even for fallback
                        
                        # Calculate center of mass
                        M = cv2.moments(mask_resized)
                        if M["m00"] > 0:
                            cX = int(M["m10"] / M["m00"])
                            cY = int(M["m01"] / M["m00"])
                            distance = np.linalg.norm(screen_center - np.array([cX, cY]))
                        else:
                            distance = float('inf')
                        
                        # Score components
                        area_score = min(mask_area / (img_area * 0.3), 1.0)  # Normalize area
                        max_distance = np.linalg.norm(screen_center)
                        distance_score = 1.0 - min(distance / max_distance if max_distance > 0 else 1.0, 1.0)
                        
                        # Weighted score - more emphasis on coherence
                        total_score = area_score * 0.3 + distance_score * 0.3 + coherence_score * 0.4
                        
                        # Store mask with its score and metadata
                        mask_entry = {
                            'mask': mask_resized,
                            'score': total_score,
                            'area': mask_area,
                            'coherence': coherence_score,
                            'threshold': threshold,
                            'idx': idx
                        }
                        
                        all_valid_masks.append(mask_entry)
                        
                        # Keep track of best
                        if total_score > best_score:
                            best_score = total_score
                            best_mask = mask_resized
                            logger.debug(f"New best mask: idx={idx}, threshold={threshold}, "
                                       f"score={total_score:.3f}, coherence={coherence_score:.3f}")
                        
                        break  # Found a good threshold for this mask, move to next
                        
                    except cv2.error as cv_err:
                        continue
                    except Exception as e:
                        continue
                    
            except Exception as e:
                continue
        
        # If we found masks, refine the best one
        if best_mask is not None:
            logger.info(f"Selected best mask with score: {best_score:.3f}")
            
            # Check for fragmentation and fix if needed
            fixed_mask, was_fragmented = detect_and_fix_fragmentation(best_mask)
            if was_fragmented:
                logger.info("Mask was fragmented - kept only largest component")
                best_mask = fixed_mask
            
            # Refine the mask
            refined_mask = refine_mask(best_mask)
            
            # If refinement changed the mask significantly, use refined version
            original_area = np.sum(best_mask == 255)
            refined_area = np.sum(refined_mask == 255)
            
            if refined_area > 0 and original_area > 0:
                area_ratio = refined_area / original_area
                if area_ratio > 0.7:  # Refined mask kept at least 70% of original
                    logger.debug(f"Using refined mask (area ratio: {area_ratio:.2f})")
                    return refined_mask, best_score
                else:
                    logger.debug(f"Refinement changed too much ({area_ratio:.2f}), using original")
                    return best_mask, best_score
            
            return refined_mask, best_score
        
        # Fallback: If we have valid masks but no best (shouldn't happen), use best available
        if all_valid_masks:
            logger.warning("Using best available mask from valid list")
            best_entry = max(all_valid_masks, key=lambda x: x['score'])
            return best_entry['mask'], best_entry['score']
        
        # Ultimate fallback: create center mask
        logger.warning("No mask found, creating fallback mask from center region")
        fallback_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        center_h, center_w = img_h // 4, img_w // 4
        fallback_mask[center_h:3*center_h, center_w:3*center_w] = 255
        return fallback_mask, 0.0
        
    except Exception as e:
        logger.error(f"Mask extraction failed: {e}")
        # Ultimate fallback mask
        fallback_mask = np.ones((img_h, img_w), dtype=np.uint8) * 255
        return fallback_mask, 0.0
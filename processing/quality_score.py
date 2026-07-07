"""
Quality scoring for leaf isolation results
"""

import cv2
import numpy as np
from utils.logger import get_logger

logger = get_logger()

def calculate_quality_score(cropped_leaf, mask, original_img):
    """
    Calculate a comprehensive quality score for the isolated leaf
    Returns: (score, breakdown)
    """
    if cropped_leaf is None or cropped_leaf.size == 0:
        return 0.0, {'error': 'Empty leaf'}
    
    if mask is None or mask.size == 0:
        return 0.0, {'error': 'Empty mask'}
    
    # Ensure mask is the right type and shape
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    
    # Ensure mask is binary (0 or 255)
    if np.max(mask) > 1:
        mask = (mask > 0).astype(np.uint8) * 255
    
    scores = {}
    
    # 1. Mask quality (how clean is the mask)
    scores['mask_quality'] = calculate_mask_quality(mask)
    
    # 2. Edge quality (how sharp are the edges)
    scores['edge_quality'] = calculate_edge_quality(mask, cropped_leaf)
    
    # 3. Color quality (how natural are the colors)
    scores['color_quality'] = calculate_color_quality(cropped_leaf)
    
    # 4. Completeness (how much of the leaf was captured)
    scores['completeness'] = calculate_completeness(mask, original_img)
    
    # 5. Balance (how well centered is the leaf)
    scores['balance'] = calculate_balance(mask, original_img)
    
    # Weighted average
    weights = {
        'mask_quality': 0.30,
        'edge_quality': 0.25,
        'color_quality': 0.20,
        'completeness': 0.15,
        'balance': 0.10
    }
    
    total_score = 0
    for key, weight in weights.items():
        if key in scores:
            total_score += scores[key] * weight
    
    return total_score, scores

def calculate_mask_quality(mask):
    """
    Evaluate mask quality: smoothness, coherence, holes
    """
    # Check for holes
    mask_area = np.sum(mask == 255)
    total_area = mask.shape[0] * mask.shape[1]
    
    if mask_area == 0:
        return 0.0
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    
    largest = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)
    
    # Coherence (how well the mask covers its convex hull)
    coherence = mask_area / hull_area if hull_area > 0 else 0
    
    # Smoothness (measure of jagged edges)
    perimeter = cv2.arcLength(largest, True)
    smoothness = mask_area / (perimeter * perimeter) if perimeter > 0 else 0
    smoothness = min(smoothness * 1000, 1.0)  # Normalize
    
    # Combined score
    score = coherence * 0.6 + smoothness * 0.4
    
    return min(score, 1.0)

def calculate_edge_quality(mask, leaf):
    """
    Evaluate edge quality: sharpness, clarity
    """
    try:
        # Ensure mask is correct type
        if mask.dtype != np.uint8:
            mask = mask.astype(np.uint8)
        
        # Ensure mask is binary
        if np.max(mask) > 1:
            mask = (mask > 0).astype(np.uint8) * 255
        
        # Use Canny edge detection on the leaf
        gray = cv2.cvtColor(leaf, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Ensure edges is correct type
        if edges.dtype != np.uint8:
            edges = edges.astype(np.uint8)
        
        # Apply mask to only consider leaf edges - ensure same size
        if edges.shape != mask.shape:
            mask = cv2.resize(mask, (edges.shape[1], edges.shape[0]))
        
        # Use bitwise_and with proper types
        masked_edges = cv2.bitwise_and(edges, edges, mask=mask)
        
        edge_pixels = np.sum(masked_edges > 0)
        mask_area = np.sum(mask == 255)
        
        if mask_area == 0:
            return 0.0
        
        # Good leaves have a balance of edges
        edge_density = edge_pixels / mask_area if mask_area > 0 else 0
        
        # Score based on edge density (optimal range)
        if 0.05 < edge_density < 0.30:
            score = 1.0
        elif edge_density > 0.30:
            score = 1.0 - (edge_density - 0.30) / 0.70  # Too many edges (noise)
        else:
            score = edge_density / 0.05  # Too few edges (blurry)
        
        return max(0, min(score, 1.0))
        
    except Exception as e:
        logger.warning(f"Edge quality calculation failed: {e}")
        return 0.5  # Return neutral score on failure

def calculate_color_quality(leaf):
    """
    Evaluate color quality: natural color distribution
    """
    try:
        hsv = cv2.cvtColor(leaf, cv2.COLOR_BGR2HSV)
        
        # Check for natural green distribution
        green_mask = (hsv[:,:,0] > 35) & (hsv[:,:,0] < 85)
        green_ratio = np.sum(green_mask) / (leaf.shape[0] * leaf.shape[1])
        
        # Check saturation (natural leaves have good saturation)
        saturation = np.mean(hsv[:,:,1])
        saturation_score = min(saturation / 128, 1.0)
        
        # Check value (brightness)
        value = np.mean(hsv[:,:,2])
        value_score = min(value / 128, 1.0)
        
        # Combined score
        score = green_ratio * 0.4 + saturation_score * 0.3 + value_score * 0.3
        
        return min(score, 1.0)
        
    except Exception as e:
        logger.warning(f"Color quality calculation failed: {e}")
        return 0.5

def calculate_completeness(mask, original_img):
    """
    Evaluate how complete the leaf extraction is
    """
    try:
        mask_area = np.sum(mask == 255)
        img_area = original_img.shape[0] * original_img.shape[1]
        
        # Leaf should be a reasonable size
        area_ratio = mask_area / img_area if img_area > 0 else 0
        
        # Score: best around 20-50% of image
        if 0.10 <= area_ratio <= 0.60:
            score = 1.0
        elif area_ratio > 0.60:
            score = 1.0 - (area_ratio - 0.60) / 0.40
        else:
            score = area_ratio / 0.10
        
        return max(0, min(score, 1.0))
        
    except Exception as e:
        logger.warning(f"Completeness calculation failed: {e}")
        return 0.5

def calculate_balance(mask, original_img):
    """
    Evaluate how well centered the leaf is
    """
    try:
        h, w = mask.shape
        img_center = np.array([w/2, h/2])
        
        # Calculate mask center of mass
        M = cv2.moments(mask)
        if M["m00"] == 0:
            return 0.0
        
        mask_center = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
        
        # Calculate distance from center
        distance = np.linalg.norm(mask_center - img_center)
        max_distance = np.linalg.norm(img_center)
        
        # Score based on distance
        if max_distance == 0:
            return 1.0
        
        score = 1.0 - min(distance / max_distance, 1.0)
        return score
        
    except Exception as e:
        logger.warning(f"Balance calculation failed: {e}")
        return 0.5

def get_quality_grade(score):
    """Get a letter grade based on quality score"""
    if score >= 0.85:
        return 'A', 'Excellent'
    elif score >= 0.70:
        return 'B', 'Good'
    elif score >= 0.55:
        return 'C', 'Fair'
    elif score >= 0.40:
        return 'D', 'Poor'
    else:
        return 'F', 'Failed'
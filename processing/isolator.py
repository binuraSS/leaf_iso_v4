"""
Leaf isolation with mask refinement
"""

import cv2
import numpy as np
from utils.logger import get_logger
from processing.mask_refinement import refine_mask, smooth_mask_edges

logger = get_logger()

def get_leaf_bounding_box(mask_resized):
    """
    Extract bounding box from mask with multiple fallback strategies
    """
    try:
        # Try standard contour extraction
        contours, hierarchy = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours or len(contours) == 0:
            logger.warning("No contours found, trying alternative method")
            # Try with different threshold
            _, mask_binary = cv2.threshold(mask_resized, 127, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                # Ultimate fallback: use entire mask as bounding box
                y_indices, x_indices = np.where(mask_resized > 0)
                if len(y_indices) > 0 and len(x_indices) > 0:
                    x, y = np.min(x_indices), np.min(y_indices)
                    w, h = np.max(x_indices) - x, np.max(y_indices) - y
                    return x, y, w, h
                return 0, 0, mask_resized.shape[1], mask_resized.shape[0]
        
        # Select largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        # Skip if contour is too small
        if area < 100:  # Arbitrary minimum area
            logger.warning("Largest contour too small, using fallback")
            return 0, 0, mask_resized.shape[1], mask_resized.shape[0]
        
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Ensure bounds are within image
        x = max(0, x)
        y = max(0, y)
        w = min(w, mask_resized.shape[1] - x)
        h = min(h, mask_resized.shape[0] - y)
        
        # Add small padding (5 pixels) for cleaner crop
        padding = 5
        x = max(0, x - padding)
        y = max(0, y - padding)
        w = min(mask_resized.shape[1] - x, w + 2*padding)
        h = min(mask_resized.shape[0] - y, h + 2*padding)
        
        logger.info(f"Leaf bounding box (with padding): x={x}, y={y}, w={w}, h={h}")
        return x, y, w, h
        
    except Exception as e:
        logger.error(f"Failed to get bounding box: {e}")
        return 0, 0, mask_resized.shape[1], mask_resized.shape[0]

def isolate_leaf(img, mask_resized):
    """
    Isolate leaf using mask and crop
    """
    # First, refine the mask
    logger.info("Refining mask...")
    mask_refined = refine_mask(mask_resized)
    
    # Apply mask to isolate leaf
    isolated_leaf = cv2.bitwise_and(img, img, mask=mask_refined)
    
    # Locate the bounding dimensions of the mask to slice out empty canvas space
    x, y, w, h = get_leaf_bounding_box(mask_refined)
    
    # Crop the blacked-out array tightly to the leaf edges
    cropped_isolated_leaf = isolated_leaf[y:y+h, x:x+w]
    
    # Validate crop
    if cropped_isolated_leaf.size == 0:
        logger.warning("Empty crop detected, using full image")
        cropped_isolated_leaf = isolated_leaf
    
    logger.info(f"Final crop dimensions: {cropped_isolated_leaf.shape}")
    return cropped_isolated_leaf
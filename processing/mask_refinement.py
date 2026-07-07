"""
Mask refinement - clean up and improve masks
"""

import cv2
import numpy as np
from utils.logger import get_logger

logger = get_logger()

def refine_mask(mask):
    """
    Clean up the mask with multiple refinement steps
    """
    if mask is None or mask.size == 0:
        logger.warning("Cannot refine None or empty mask")
        return mask
    
    try:
        original_mask = mask.copy()
        
        # Step 1: Remove small noise (opening)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Step 2: Fill holes inside the leaf
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            for contour in contours:
                cv2.fillPoly(mask, [contour], 255)
        else:
            # If no contours found, try with different method
            contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                for contour in contours:
                    cv2.fillPoly(mask, [contour], 255)
        
        # Step 3: Close small gaps
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        # Step 4: Smooth edges (but preserve detail)
        mask = cv2.medianBlur(mask, 3)
        
        # Step 5: Remove any remaining small noise (opening)
        kernel = np.ones((2, 2), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Log changes
        original_area = np.sum(original_mask == 255)
        new_area = np.sum(mask == 255)
        logger.debug(f"Mask area: {original_area} -> {new_area} ({(new_area/original_area*100):.1f}%)" if original_area > 0 else "Mask area: 0")
        
        return mask
        
    except Exception as e:
        logger.error(f"Mask refinement failed: {e}")
        return mask  # Return original on failure

def refine_mask_aggressive(mask):
    """
    More aggressive refinement for messy masks
    """
    if mask is None or mask.size == 0:
        return mask
    
    try:
        # More aggressive morphological operations
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Only keep largest component
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            # Keep only the largest contour
            largest = max(contours, key=cv2.contourArea)
            mask = np.zeros_like(mask)
            cv2.drawContours(mask, [largest], -1, 255, -1)
        
        return mask
        
    except Exception as e:
        logger.error(f"Aggressive mask refinement failed: {e}")
        return mask

def fill_mask_holes(mask):
    """
    Specifically fill holes in the mask
    """
    if mask is None or mask.size == 0:
        return mask
    
    try:
        # Find all contours
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return mask
        
        # Fill all contours (including holes)
        result = np.zeros_like(mask)
        for contour in contours:
            cv2.drawContours(result, [contour], -1, 255, -1)
        
        return result
        
    except Exception as e:
        logger.error(f"Fill holes failed: {e}")
        return mask

def smooth_mask_edges(mask, kernel_size=3):
    """
    Smooth the edges of the mask
    """
    if mask is None or mask.size == 0:
        return mask
    
    try:
        # Use median blur for edge smoothing
        smoothed = cv2.medianBlur(mask, kernel_size)
        return smoothed
        
    except Exception as e:
        logger.error(f"Edge smoothing failed: {e}")
        return mask

def detect_and_fix_fragmentation(mask):
    """
    Detect if mask is too fragmented and fix it
    """
    if mask is None or mask.size == 0:
        return mask, False
    
    try:
        # Count number of separate components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        
        if num_labels <= 2:  # Background + 1 object, no fragmentation
            return mask, False
        
        # More than one component found
        logger.debug(f"Found {num_labels-1} separate components in mask")
        
        # Keep only the largest component
        areas = stats[1:, cv2.CC_STAT_AREA]  # Skip background
        if len(areas) > 0:
            largest_idx = np.argmax(areas) + 1  # +1 for background offset
            fixed_mask = np.zeros_like(mask)
            fixed_mask[labels == largest_idx] = 255
            return fixed_mask, True
        
        return mask, False
        
    except Exception as e:
        logger.error(f"Fragmentation detection failed: {e}")
        return mask, False
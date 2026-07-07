"""
Compare multiple results side-by-side
"""

import cv2
import numpy as np
from utils.logger import get_logger

logger = get_logger()

def compare_results(original, isolated, mask, overlay=True):
    """
    Create a comparison view: Original, Isolated, Overlay
    """
    h, w = original.shape[:2]
    
    # Resize all to same height
    target_h = 400
    scale = target_h / h if h > 0 else 1
    
    if scale != 1:
        new_w = int(w * scale)
        original_resized = cv2.resize(original, (new_w, target_h))
        isolated_resized = cv2.resize(isolated, (new_w, target_h))
    else:
        original_resized = original.copy()
        isolated_resized = isolated.copy()
    
    # Create overlay
    if overlay and mask is not None:
        overlay_img = original_resized.copy()
        mask_resized = cv2.resize(mask, (original_resized.shape[1], original_resized.shape[0]))
        # Green overlay for mask
        overlay_img[mask_resized > 0] = overlay_img[mask_resized > 0] * 0.6 + np.array([0, 255, 0]) * 0.4
    else:
        overlay_img = original_resized.copy()
    
    # Add labels
    label_height = 30
    comparison = np.zeros((target_h + label_height, w*3, 3), dtype=np.uint8)
    
    # Place images
    comparison[:target_h, :w] = original_resized
    comparison[:target_h, w:2*w] = isolated_resized
    comparison[:target_h, 2*w:3*w] = overlay_img
    
    # Add labels
    cv2.putText(comparison, "Original", (10, target_h + 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(comparison, "Isolated", (w + 10, target_h + 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(comparison, "Overlay", (2*w + 10, target_h + 20), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    return comparison

def display_comparison(original, isolated, mask, window_name="Comparison View"):
    """
    Display comparison view in a window
    """
    comparison = compare_results(original, isolated, mask)
    
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1200, 500)
    cv2.imshow(window_name, comparison)
    cv2.waitKey(0)
    cv2.destroyWindow(window_name)

def show_before_after(original, isolated, mask, quality_score=None):
    """
    Show before/after with quality score overlay
    """
    from processing.quality_score import get_quality_grade
    
    # Create comparison
    comparison = compare_results(original, isolated, mask)
    
    # Add quality score if available
    if quality_score is not None:
        grade, label = get_quality_grade(quality_score)
        text = f"Quality: {label} ({quality_score:.1%})"
        cv2.putText(comparison, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (0, 255, 0) if quality_score > 0.7 else (0, 165, 255) if quality_score > 0.4 else (0, 0, 255), 
                   2, cv2.LINE_AA)
    
    cv2.namedWindow("Before/After", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Before/After", 1200, 500)
    cv2.imshow("Before/After", comparison)
    cv2.waitKey(0)
    cv2.destroyWindow("Before/After")
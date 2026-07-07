"""
Interactive mask refinement with mouse controls
"""

import cv2
import numpy as np
from utils.logger import get_logger

logger = get_logger()

def interactive_refinement(img, mask, window_name="Refine Mask"):
    """
    Allow user to manually refine the mask with mouse controls
    
    Controls:
    - Left Click: Add to mask (paint white)
    - Right Click: Erase from mask (paint black)
    - r: Toggle to refine mode (smooth edges)
    - +/-: Increase/decrease brush size
    - Space: Accept and continue
    - ESC: Cancel and use original
    """
    if img is None or mask is None:
        logger.warning("Cannot refine None image or mask")
        return mask
    
    current_mask = mask.copy()
    drawing = False
    brush_size = 10
    mode = 'paint'  # 'paint', 'erase', 'refine'
    last_point = None
    
    # Create display image with overlay
    display_img = img.copy()
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal drawing, current_mask, brush_size, mode, last_point, display_img
        
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            last_point = (x, y)
            # Paint with left click
            if mode == 'paint':
                cv2.circle(current_mask, (x, y), brush_size, 255, -1)
            elif mode == 'erase':
                cv2.circle(current_mask, (x, y), brush_size, 0, -1)
            update_display()
            
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            last_point = (x, y)
            if mode == 'paint':
                cv2.line(current_mask, last_point, (x, y), 255, brush_size*2)
            elif mode == 'erase':
                cv2.line(current_mask, last_point, (x, y), 0, brush_size*2)
            update_display()
            
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Right click to erase
            cv2.circle(current_mask, (x, y), brush_size, 0, -1)
            update_display()
    
    def update_display():
        """Update the display image with current mask overlay"""
        nonlocal display_img
        # Create overlay
        overlay = img.copy()
        # Show mask as semi-transparent overlay
        colored_overlay = np.zeros_like(img)
        colored_overlay[current_mask > 0] = [0, 255, 0]  # Green overlay
        
        # Blend
        display_img = cv2.addWeighted(img, 0.6, colored_overlay, 0.4, 0)
        
        # Add guide text
        info_text = f"Mode: {mode.upper()} | Brush: {brush_size} | L: Paint | R: Erase | +/-: Size | SPACE: Accept | ESC: Cancel"
        cv2.putText(display_img, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Show brush size indicator
        cv2.circle(display_img, (30, 60), brush_size, (0, 255, 0), 1)
        
        cv2.imshow(window_name, display_img)
    
    # Setup window
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    logger.info("Interactive refinement started. Use mouse to refine mask.")
    logger.info("Controls: L=Add, R=Erase, +/-=Brush size, SPACE=Accept, ESC=Cancel")
    
    # Main loop
    while True:
        update_display()
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' '):  # Space to accept
            logger.info("Interactive refinement accepted")
            break
            
        elif key == 27:  # ESC to cancel
            logger.info("Interactive refinement cancelled, using original mask")
            current_mask = mask.copy()
            break
            
        elif key == ord('r'):  # Toggle refine mode
            if mode == 'paint':
                mode = 'erase'
            elif mode == 'erase':
                mode = 'refine'
            else:
                mode = 'paint'
            logger.info(f"Mode: {mode.upper()}")
            
        elif key == ord('+') or key == ord('='):
            brush_size = min(brush_size + 2, 50)
            logger.info(f"Brush size: {brush_size}")
            
        elif key == ord('-') or key == ord('_'):
            brush_size = max(brush_size - 2, 2)
            logger.info(f"Brush size: {brush_size}")
            
        elif key == ord('f'):  # Fill holes
            fill_holes(current_mask)
            logger.info("Filled holes in mask")
            
        elif key == ord('s'):  # Smooth edges
            kernel = np.ones((3, 3), np.uint8)
            current_mask = cv2.morphologyEx(current_mask, cv2.MORPH_OPEN, kernel)
            current_mask = cv2.morphologyEx(current_mask, cv2.MORPH_CLOSE, kernel)
            logger.info("Smoothed mask edges")
    
    cv2.destroyWindow(window_name)
    return current_mask

def fill_holes(mask):
    """Fill holes in the mask"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        cv2.fillPoly(mask, [contour], 255)
    return mask

def quick_refine_mask(img, mask):
    """
    Quick automated refinement without interactive input
    """
    # 1. Fill holes
    mask = fill_holes(mask)
    
    # 2. Remove small noise
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # 3. Close gaps
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # 4. Smooth edges
    mask = cv2.medianBlur(mask, 3)
    
    return mask
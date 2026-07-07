"""
Helper functions and utilities
"""

import time
from contextlib import contextmanager
from functools import wraps
import numpy as np
import cv2

@contextmanager
def timer(operation_name, logger):
    """
    Context manager for timing operations
    
    Usage:
        with timer("My operation", logger):
            # do something
    """
    start = time.time()
    yield
    elapsed = time.time() - start
    logger.info(f"{operation_name} completed in {elapsed:.2f}s")

def timer_decorator(operation_name=None):
    """
    Decorator for timing functions
    
    Usage:
        @timer_decorator("My function")
        def my_function():
            pass
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Try to get logger from args or kwargs
            logger = kwargs.get('logger', None)
            if not logger:
                for arg in args:
                    if hasattr(arg, 'info') and hasattr(arg, 'error'):
                        logger = arg
                        break
                if not logger:
                    import logging
                    logger = logging.getLogger(__name__)
            
            start = time.time()
            result = func(*args, **kwargs)
            elapsed = time.time() - start
            name = operation_name or func.__name__
            logger.info(f"{name} completed in {elapsed:.2f}s")
            return result
        return wrapper
    return decorator

def validate_image(img):
    """
    Validate image is readable and has correct format
    
    Returns:
        (is_valid, error_message)
    """
    if img is None:
        return False, "Image is None"
    if not isinstance(img, np.ndarray):
        return False, "Image is not a numpy array"
    if len(img.shape) not in [2, 3]:
        return False, f"Invalid image shape: {img.shape}"
    if img.shape[0] == 0 or img.shape[1] == 0:
        return False, f"Image has zero dimension: {img.shape}"
    return True, "Valid"

def normalize_bbox(x, y, w, h, img_w, img_h):
    """
    Ensure bounding box is within image boundaries
    
    Returns:
        (x, y, w, h) as integers within bounds
    """
    # Convert to int
    x, y, w, h = int(x), int(y), int(w), int(h)
    
    # Clamp to image boundaries
    x = max(0, min(x, img_w - 1))
    y = max(0, min(y, img_h - 1))
    w = min(w, img_w - x)
    h = min(h, img_h - y)
    
    # Ensure minimum size
    if w < 1:
        w = 1
    if h < 1:
        h = 1
    
    return x, y, w, h

def resize_to_fit(image, max_width=1000, max_height=700):
    """
    Resize image to fit within max dimensions while maintaining aspect ratio
    
    Returns:
        (resized_image, scale_factor)
    """
    h, w = image.shape[:2]
    
    # Calculate scaling factor
    scale_w = max_width / w
    scale_h = max_height / h
    scale_factor = min(scale_w, scale_h, 1.0)  # Don't upscale
    
    if scale_factor < 1.0:
        new_w = int(w * scale_factor)
        new_h = int(h * scale_factor)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, scale_factor
    
    return image, 1.0

def get_image_center(img):
    """Get the center point of an image"""
    h, w = img.shape[:2]
    return np.array([w / 2, h / 2])

def compute_iou(box1, box2):
    """
    Compute Intersection over Union between two bounding boxes
    
    Box format: [x1, y1, x2, y2]
    """
    # Get coordinates
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Calculate intersection
    x_left = max(x1_1, x1_2)
    y_top = max(y1_1, y1_2)
    x_right = min(x2_1, x2_2)
    y_bottom = min(y2_1, y2_2)
    
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    
    # Calculate union
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - intersection_area
    
    if union_area == 0:
        return 0.0
    
    return intersection_area / union_area

def ensure_directory(path):
    """Ensure a directory exists, create if it doesn't"""
    import os
    os.makedirs(path, exist_ok=True)

def get_file_extension(filepath):
    """Get the file extension without the dot"""
    import os
    return os.path.splitext(filepath)[1].lower().replace('.', '')

def is_image_file(filepath):
    """Check if a file is an image based on extension"""
    valid_extensions = {'jpg', 'jpeg', 'png', 'tiff', 'tif', 'bmp', 'webp'}
    ext = get_file_extension(filepath)
    return ext in valid_extensions

def batch_generator(items, batch_size):
    """Generate batches from a list of items"""
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]

def get_timestamp():
    """Get current timestamp as string"""
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def create_safe_filename(filename):
    """Create a safe filename by removing invalid characters"""
    import re
    # Remove invalid characters
    safe = re.sub(r'[<>:"/\\|?*]', '_', filename)
    # Remove trailing spaces and dots
    safe = safe.strip('. ')
    return safe
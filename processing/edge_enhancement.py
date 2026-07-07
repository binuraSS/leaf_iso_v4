"""
Adaptive edge enhancement - adjusts based on image characteristics
"""

import cv2
import numpy as np
from utils.logger import get_logger

logger = get_logger()

def amplify_leaf_edges(img):
    """
    Adaptive edge enhancement based on image statistics
    """
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Calculate image statistics
        variance = np.var(gray)
        mean_intensity = np.mean(gray)
        
        # Adaptive parameters based on image characteristics
        if variance < 500:  # Low detail image
            sigma = 3
            strength = 1.8  # Stronger sharpening
            logger.debug("Low detail image: strong sharpening")
        elif variance < 1500:  # Medium detail
            sigma = 5
            strength = 1.5
            logger.debug("Medium detail image: standard sharpening")
        else:  # High detail
            sigma = 7
            strength = 1.2  # Lighter sharpening to avoid artifacts
            logger.debug("High detail image: light sharpening")
        
        # Apply adaptive sharpening
        blurred = cv2.GaussianBlur(img, (sigma*2+1, sigma*2+1), 0)
        sharpened = cv2.addWeighted(img, strength, blurred, 1-strength, 0)
        
        # Optional: Add CLAHE for low contrast images
        if mean_intensity < 100:  # Dark image
            logger.debug("Dark image detected: applying CLAHE")
            lab = cv2.cvtColor(sharpened, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            l = clahe.apply(l)
            lab = cv2.merge((l, a, b))
            sharpened = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return sharpened
        
    except Exception as e:
        logger.error(f"Adaptive edge enhancement failed: {e}")
        # Fallback to original method
        try:
            blurred = cv2.GaussianBlur(img, (5, 5), 0)
            sharpened = cv2.addWeighted(img, 1.5, blurred, -0.5, 0)
            return sharpened
        except:
            return img  # Ultimate fallback

def amplify_leaf_edges_original(img):
    """
    Original edge enhancement (kept for reference)
    """
    try:
        blurred = cv2.GaussianBlur(img, (5, 5), 0)
        sharpened = cv2.addWeighted(img, 1.5, blurred, -0.5, 0)
        return sharpened
    except Exception as e:
        logger.error(f"Edge enhancement failed: {e}")
        return img
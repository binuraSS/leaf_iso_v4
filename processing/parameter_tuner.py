"""
Smart parameter tuning to find optimal settings for each image
"""

import cv2
import numpy as np
from itertools import product
from utils.logger import get_logger

logger = get_logger()

def tune_parameters(img, param_ranges=None, max_trials=10):
    """
    Search for optimal parameters for the current image
    
    Args:
        img: Input image
        param_ranges: Dictionary of parameter ranges to search
        max_trials: Maximum number of trials (to avoid long searches)
    
    Returns:
        best_params: Dictionary of optimal parameters
    """
    if param_ranges is None:
        param_ranges = {
            'gaussian_sigma': [3, 5, 7],
            'sharp_strength': [1.2, 1.5, 1.8],
            'sam_threshold': [0.3, 0.4, 0.5],
            'clahe_clip': [1.5, 2.0, 2.5]
        }
    
    logger.info("Starting parameter tuning...")
    
    best_score = -1
    best_params = None
    
    # Generate all combinations (limited by max_trials)
    combinations = list(product(*param_ranges.values()))
    
    # Randomize order for faster convergence
    import random
    random.shuffle(combinations)
    
    # Limit trials
    combinations = combinations[:max_trials]
    
    for combo in combinations:
        params = dict(zip(param_ranges.keys(), combo))
        
        # Run with these parameters
        score = evaluate_parameters(img, params)
        
        logger.debug(f"Trial: {params} -> Score: {score:.3f}")
        
        if score > best_score:
            best_score = score
            best_params = params
            
        # Early exit if we find a very good result
        if best_score > 0.9:
            logger.info(f"Found excellent parameters early: {best_params}")
            break
    
    logger.info(f"Best parameters: {best_params} (score: {best_score:.3f})")
    return best_params

def evaluate_parameters(img, params):
    """
    Evaluate a set of parameters on the image
    """
    try:
        # Apply parameters
        sigma = params.get('gaussian_sigma', 5)
        strength = params.get('sharp_strength', 1.5)
        
        # Custom edge enhancement
        blurred = cv2.GaussianBlur(img, (sigma*2+1, sigma*2+1), 0)
        enhanced = cv2.addWeighted(img, strength, blurred, 1-strength, 0)
        
        # Add CLAHE if specified
        if params.get('clahe_clip', 0) > 0:
            lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=params['clahe_clip'], tileGridSize=(8,8))
            l = clahe.apply(l)
            lab = cv2.merge((l, a, b))
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # Quick quality assessment of the enhanced image
        # Higher variance usually means better contrast
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        variance = np.var(gray)
        
        # Edge strength
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (gray.shape[0] * gray.shape[1])
        
        # Score: balance of contrast and edge detail
        score = 0
        if 100 < variance < 3000:
            score += 0.5
        elif variance > 3000:
            score += 0.3
        else:
            score += 0.1
        
        if 0.05 < edge_density < 0.30:
            score += 0.5
        elif edge_density > 0.30:
            score += 0.3
        else:
            score += 0.1
        
        return score
        
    except Exception as e:
        logger.warning(f"Parameter evaluation failed: {e}")
        return 0

def auto_tune_pipeline(img, model_manager, config):
    """
    Automatically tune parameters and run the pipeline
    """
    logger.info("Auto-tuning pipeline parameters...")
    
    # Find optimal parameters
    best_params = tune_parameters(img)
    
    # Apply parameters to pipeline
    sigma = best_params.get('gaussian_sigma', 5)
    strength = best_params.get('sharp_strength', 1.5)
    threshold = best_params.get('sam_threshold', 0.5)
    
    # Use custom edge enhancement
    blurred = cv2.GaussianBlur(img, (sigma*2+1, sigma*2+1), 0)
    enhanced = cv2.addWeighted(img, strength, blurred, 1-strength, 0)
    
    # Run YOLO
    yolo_results = model_manager.detect_boxes(enhanced)
    
    # Extract masks with custom threshold
    # This requires modifications to mask_extractor to accept threshold parameter
    
    return enhanced, yolo_results, threshold
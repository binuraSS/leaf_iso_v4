"""
Validate leaf isolation quality and provide confidence scores
"""

import cv2
import numpy as np
from utils.logger import get_logger

logger = get_logger()

def validate_leaf_isolation(cropped_leaf, mask, original_img):
    """
    Validate that the isolated object looks like a leaf
    Returns: (confidence_score, checks_list, passed_checks)
    """
    if cropped_leaf is None or cropped_leaf.size == 0:
        logger.warning("Cannot validate empty leaf")
        return 0.0, [], False
    
    if mask is None or mask.size == 0:
        logger.warning("Cannot validate empty mask")
        return 0.0, [], False
    
    checks = []
    
    # 1. Check for green color (most leaves)
    green_check = check_green_color(cropped_leaf)
    checks.append(green_check)
    
    # 2. Check for organic shape (not rectangular)
    shape_check = check_organic_shape(mask)
    checks.append(shape_check)
    
    # 3. Check for symmetry (leaves are often symmetric)
    symmetry_check = check_symmetry(mask)
    checks.append(symmetry_check)
    
    # 4. Check aspect ratio (leaf-like proportions)
    aspect_check = check_aspect_ratio(mask)
    checks.append(aspect_check)
    
    # 5. Check size (not too small or too large)
    size_check = check_size_ratio(mask, original_img)
    checks.append(size_check)
    
    # 6. Check for black/empty areas in the leaf
    emptiness_check = check_emptiness(cropped_leaf)
    checks.append(emptiness_check)
    
    # Calculate overall confidence
    passed_checks = sum(1 for c in checks if c['passed'])
    total_checks = len(checks)
    confidence = passed_checks / total_checks if total_checks > 0 else 0
    
    # Weighted confidence (some checks are more important)
    weighted_score = 0
    for check in checks:
        weight = check.get('weight', 1.0)
        if check['passed']:
            weighted_score += weight
    total_weight = sum(c.get('weight', 1.0) for c in checks)
    weighted_confidence = weighted_score / total_weight if total_weight > 0 else 0
    
    logger.info(f"Validation: {passed_checks}/{total_checks} checks passed (conf: {confidence:.2f}, weighted: {weighted_confidence:.2f})")
    
    return weighted_confidence, checks, passed_checks > total_checks // 2

def check_green_color(img):
    """Check if the object has significant green color"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Green hue range: 35-85 in HSV
    green_mask = (hsv[:,:,0] > 35) & (hsv[:,:,0] < 85)
    green_pixels = np.sum(green_mask)
    total_pixels = img.shape[0] * img.shape[1]
    green_ratio = green_pixels / total_pixels if total_pixels > 0 else 0
    
    passed = green_ratio > 0.2  # At least 20% green
    
    return {
        'test': 'green_color',
        'passed': passed,
        'value': green_ratio,
        'description': f'Green ratio: {green_ratio:.2%}',
        'weight': 1.5  # More important for leaves
    }

def check_organic_shape(mask):
    """Check if the shape is organic (not rectangular)"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {
            'test': 'organic_shape',
            'passed': False,
            'value': 0,
            'description': 'No contours found',
            'weight': 1.0
        }
    
    largest = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)
    mask_area = np.sum(mask == 255)
    
    # Organic shapes have lower hull/mask ratio (not perfectly convex)
    organic_score = mask_area / hull_area if hull_area > 0 else 0
    
    # Highly rectangular objects will have high ratio
    passed = organic_score < 0.95  # Not too convex
    
    return {
        'test': 'organic_shape',
        'passed': passed,
        'value': organic_score,
        'description': f'Organic score: {organic_score:.2f}',
        'weight': 1.0
    }

def check_symmetry(mask):
    """Check if the mask is somewhat symmetric"""
    h, w = mask.shape
    if w < 10:
        return {
            'test': 'symmetry',
            'passed': False,
            'value': 0,
            'description': 'Mask too small for symmetry check',
            'weight': 0.5
        }
    
    # Split mask and compare halves
    left_half = mask[:, :w//2]
    right_half = cv2.flip(mask[:, w//2:], 1)
    
    # Resize to same size if needed
    if left_half.shape[1] != right_half.shape[1]:
        min_w = min(left_half.shape[1], right_half.shape[1])
        left_half = left_half[:, :min_w]
        right_half = right_half[:, :min_w]
    
    if left_half.size == 0 or right_half.size == 0:
        return {
            'test': 'symmetry',
            'passed': False,
            'value': 0,
            'description': 'Unable to compare halves',
            'weight': 0.5
        }
    
    similarity = np.mean(left_half == right_half)
    passed = similarity > 0.3  # Some symmetry expected
    
    return {
        'test': 'symmetry',
        'passed': passed,
        'value': similarity,
        'description': f'Symmetry: {similarity:.2%}',
        'weight': 0.8
    }

def check_aspect_ratio(mask):
    """Check if aspect ratio is leaf-like"""
    h, w = mask.shape
    aspect = w / h if h > 0 else 0
    
    # Leaves typically have aspect ratio between 0.3 and 5.0
    passed = 0.3 <= aspect <= 5.0
    
    return {
        'test': 'aspect_ratio',
        'passed': passed,
        'value': aspect,
        'description': f'Aspect ratio: {aspect:.2f}',
        'weight': 0.8
    }

def check_size_ratio(mask, original_img):
    """Check if the leaf is a reasonable size compared to the image"""
    mask_area = np.sum(mask == 255)
    img_area = original_img.shape[0] * original_img.shape[1]
    area_ratio = mask_area / img_area if img_area > 0 else 0
    
    # Leaf should be between 5% and 80% of the image
    passed = 0.05 <= area_ratio <= 0.80
    
    return {
        'test': 'size_ratio',
        'passed': passed,
        'value': area_ratio,
        'description': f'Size ratio: {area_ratio:.2%}',
        'weight': 1.0
    }

def check_emptiness(img):
    """Check if the cropped leaf has too much empty/black space"""
    # Check for black pixels (background)
    black_pixels = np.sum(np.all(img == [0, 0, 0], axis=2))
    total_pixels = img.shape[0] * img.shape[1]
    empty_ratio = black_pixels / total_pixels if total_pixels > 0 else 1.0
    
    # Should have less than 30% empty space
    passed = empty_ratio < 0.30
    
    return {
        'test': 'emptiness',
        'passed': passed,
        'value': empty_ratio,
        'description': f'Empty space: {empty_ratio:.2%}',
        'weight': 1.2
    }

def get_validation_summary(confidence, checks, passed):
    """Get human-readable summary of validation"""
    if confidence > 0.8:
        status = "✅ EXCELLENT - High confidence leaf isolation"
    elif confidence > 0.6:
        status = "🟡 GOOD - Acceptable quality"
    elif confidence > 0.4:
        status = "⚠️ FAIR - May need improvement"
    else:
        status = "❌ POOR - Likely failed isolation"
    
    summary = f"{status} (Confidence: {confidence:.2%})"
    details = [f"  {c['description']} - {'✅' if c['passed'] else '❌'}" for c in checks]
    
    return summary, details
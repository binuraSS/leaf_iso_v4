"""
Bounding box selection with class filtering for plant/leaf detection
"""

import numpy as np
from utils.logger import get_logger

logger = get_logger()

# Common COCO classes related to plants and leaves
# Reference: https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml
PLANT_CLASSES = {
    64: 'potted plant',
    65: 'potted plant', 
    66: 'potted plant',
    67: 'potted plant',
    68: 'potted plant',
    69: 'potted plant',
    # Add any other classes you find useful
    0: 'person',  # Sometimes people holding leaves
    1: 'bicycle',  # Could have leaves in basket
}

# Leaf/plant specific class IDs from COCO
LEAF_CLASSES = {64, 65, 66, 67, 68, 69}  # Various plant/potted plant classes

def select_best_box(boxes, screen_center, img_shape):
    """
    Improved bounding box selection with class filtering
    """
    if boxes is None or len(boxes) == 0:
        return None
    
    # First, try to filter for plant/leaf classes
    plant_boxes = []
    other_boxes = []
    
    for box in boxes:
        try:
            cls = int(box.cls.item())
            if cls in LEAF_CLASSES:
                plant_boxes.append(box)
            else:
                other_boxes.append(box)
        except:
            other_boxes.append(box)
    
    # Prefer plant boxes if any exist
    boxes_to_score = plant_boxes if plant_boxes else other_boxes
    
    if plant_boxes:
        logger.info(f"Found {len(plant_boxes)} plant/leaf class boxes")
    else:
        logger.info(f"No plant class boxes found, using {len(other_boxes)} other boxes")
    
    candidates = []
    img_h, img_w = img_shape[:2]
    img_area = img_h * img_w
    
    for box in boxes_to_score:
        try:
            xyxy = box.xyxy[0].cpu().numpy()
            xmin, ymin, xmax, ymax = xyxy
            
            # Calculate box metrics
            width = xmax - xmin
            height = ymax - ymin
            area = width * height
            
            # Skip tiny boxes (likely noise) - 1%
            if area < img_area * 0.01:
                continue
                
            box_center = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])
            distance = np.linalg.norm(screen_center - box_center)
            
            # Normalized area score
            area_score = area / img_area
            
            # Distance score (closer to center = higher)
            max_distance = np.linalg.norm(screen_center - np.array([0, 0]))
            distance_score = 1.0 - min(distance / max_distance, 1.0)
            
            # Aspect ratio score (leaves typically between 0.5 and 3.0)
            aspect_ratio = width / height if height > 0 else 1.0
            if 0.5 <= aspect_ratio <= 3.0:
                aspect_score = 1.0 - abs(aspect_ratio - 1.5) / 1.5
                aspect_score = max(0, aspect_score)
            else:
                aspect_score = 0.3  # Penalize extreme aspect ratios
            
            # Confidence score from YOLO
            confidence = float(box.conf.item())
            
            # Class bonus - if it's a plant class, give a boost
            cls = int(box.cls.item())
            class_bonus = 0.1 if cls in LEAF_CLASSES else 0.0
            
            # Composite score with weights
            total_score = (area_score * 0.35 + 
                          distance_score * 0.25 + 
                          aspect_score * 0.20 + 
                          confidence * 0.15 +
                          class_bonus)
            
            candidates.append({
                'score': total_score,
                'box': xyxy,
                'area': area,
                'distance': distance,
                'aspect_ratio': aspect_ratio,
                'confidence': confidence,
                'class': cls,
                'class_name': PLANT_CLASSES.get(cls, f'class_{cls}')
            })
            
            logger.debug(f"Box candidate: class={PLANT_CLASSES.get(cls, cls)}, "
                        f"area={area:.0f}, aspect={aspect_ratio:.2f}, "
                        f"conf={confidence:.2f}, score={total_score:.3f}")
                        
        except Exception as e:
            logger.warning(f"Error processing a bounding box: {e}")
            continue
    
    if not candidates:
        return None
    
    # Sort by score and return the best
    best = max(candidates, key=lambda x: x['score'])
    logger.info(f"Selected best box: class={best['class_name']} (score={best['score']:.3f})")
    return best['box']
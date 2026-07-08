"""
Full pipeline with adaptive edge enhancement, multi-threshold mask selection,
validation, quality scoring, fallback methods, interactive refinement,
and hybrid color analysis
"""

import argparse
import os
import sys
import cv2
import numpy as np
from ultralytics import YOLO, SAM
import logging

from utils.logger import setup_logger, get_logger
from utils.helpers import timer
from processing.edge_enhancement import amplify_leaf_edges
from processing.box_selector import select_best_box
from processing.mask_extractor import extract_leaf_mask
from processing.isolator import isolate_leaf, get_leaf_bounding_box
from processing.validation import validate_leaf_isolation, get_validation_summary
from processing.quality_score import calculate_quality_score, get_quality_grade
from processing.background_subtraction import try_sam_with_fallback


# Optional imports with fallback
try:
    from processing.interactive_refinement import interactive_refinement
except ImportError:
    interactive_refinement = None

try:
    from processing.parameter_tuner import tune_parameters
except ImportError:
    tune_parameters = None

try:
    from processing.result_comparison import show_before_after
except ImportError:
    show_before_after = None

# Import color analyzer
try:
    from processing.color_analyzer import HybridColorAnalyzer, analyze_leaf_color
    COLOR_ANALYSIS_AVAILABLE = True
except ImportError:
    HybridColorAnalyzer = None
    analyze_leaf_color = None
    COLOR_ANALYSIS_AVAILABLE = False

logger = get_logger()

def display_result(cropped_isolated_leaf, validation_info=None, quality_score=None, 
                   original_img=None, mask=None, show_comparison=False,
                   color_results=None, health_assessment=None):
    """
    Display the result in a window with optional overlays
    """
    window_name = "Phase 1 Asset Deployment Window"
    
    # Create a copy to display with overlay
    display_img = cropped_isolated_leaf.copy()
    
    # Add quality score overlay if available
    y_offset = 30
    if quality_score is not None:
        grade, label = get_quality_grade(quality_score)
        text = f"Quality: {label} ({quality_score:.1%})"
        cv2.putText(display_img, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (0, 255, 0) if quality_score > 0.7 else (0, 165, 255) if quality_score > 0.4 else (0, 0, 255), 
                   2, cv2.LINE_AA)
        y_offset += 30
    
    # Add health assessment overlay if available
    if health_assessment and 'category' in health_assessment:
        health_text = f"Health: {health_assessment['category']} ({health_assessment.get('health_score', 0):.1f}/100)"
        # Color based on health
        health_score = health_assessment.get('health_score', 0)
        if health_score > 75:
            color = (0, 255, 0)  # Green
        elif health_score > 50:
            color = (0, 255, 255)  # Yellow
        else:
            color = (0, 0, 255)  # Red
        
        cv2.putText(display_img, health_text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                   0.7, color, 2, cv2.LINE_AA)
        y_offset += 30
    
    # Add analysis mode if available
    if color_results and 'analysis_mode' in color_results:
        mode_text = f"Color Mode: {color_results['analysis_mode'].upper()}"
        cv2.putText(display_img, mode_text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX,
                   0.5, (200, 200, 200), 1, cv2.LINE_AA)
    
    # Show comparison if requested and available
    if show_comparison and original_img is not None and mask is not None and show_before_after is not None:
        show_before_after(original_img, cropped_isolated_leaf, mask, quality_score)
        return
    
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    # Calculate desktop window display constraints
    screen_max_width = 1000
    screen_max_height = 700
    ch, cw = display_img.shape[:2]
    
    # Avoid division by zero
    if cw > 0 and ch > 0:
        scaling_factor = min(screen_max_width / cw, screen_max_height / ch)
        
        if scaling_factor < 1.0:
            cv2.resizeWindow(window_name, int(cw * scaling_factor), int(ch * scaling_factor))
        else:
            cv2.resizeWindow(window_name, min(cw, screen_max_width), min(ch, screen_max_height))
    else:
        cv2.resizeWindow(window_name, 800, 600)
    
    # Log validation info
    if validation_info:
        summary, details = validation_info
        logger.info("\n" + "="*50)
        logger.info("VALIDATION RESULTS:")
        logger.info(summary)
        for detail in details:
            logger.info(detail)
        logger.info("="*50)
    
    if quality_score is not None:
        grade, label = get_quality_grade(quality_score)
        logger.info(f"Quality Score: {quality_score:.1%} ({grade}) - {label}")
    
    # Log color analysis results
    if color_results:
        logger.info("\n" + "="*50)
        logger.info("COLOR ANALYSIS RESULTS:")
        logger.info(f"  Mode: {color_results.get('analysis_mode', 'N/A')}")
        logger.info(f"  Total Pixels: {color_results.get('total_pixels', 0):,}")
        logger.info(f"  Samples Used: {color_results.get('samples_used', 0):,}")
        logger.info(f"  Analysis Time: {color_results.get('analysis_time_ms', 0):.1f}ms")
        
        if 'statistics' in color_results:
            stats = color_results['statistics']
            mean = stats.get('mean', [0, 0, 0])
            std = stats.get('std', [0, 0, 0])
            logger.info(f"  Mean RGB: [{mean[0]:.0f}, {mean[1]:.0f}, {mean[2]:.0f}]")
            logger.info(f"  Std RGB: [{std[0]:.0f}, {std[1]:.0f}, {std[2]:.0f}]")
        
        if 'dominant_colors' in color_results and color_results['dominant_colors']:
            logger.info("  Dominant Colors:")
            for i, color in enumerate(color_results['dominant_colors'][:3], 1):
                rgb = color['rgb']
                pct = color['percentage']
                hex_color = color.get('hex', '#000000')
                logger.info(f"    {i}. RGB{tuple(rgb)} - {pct:.1f}% - {hex_color}")
        
        if 'ratios' in color_results:
            ratios = color_results['ratios']
            logger.info("  Color Ratios:")
            logger.info(f"    Green/Red: {ratios.get('green_red_ratio', 0):.2f}")
            logger.info(f"    Chlorophyll Index: {ratios.get('chlorophyll_index', 0):.2f}")
            logger.info(f"    Color Uniformity: {color_results.get('color_uniformity', 0)*100:.1f}%")
    
    if health_assessment:
        logger.info("\n" + "="*50)
        logger.info("HEALTH ASSESSMENT:")
        logger.info(f"  Score: {health_assessment.get('health_score', 0):.1f}/100")
        logger.info(f"  Category: {health_assessment.get('category', 'Unknown')}")
        if 'indicators' in health_assessment:
            for key, value in health_assessment['indicators'].items():
                logger.info(f"  {key.replace('_', ' ').title()}: {value}")
        if 'recommendations' in health_assessment and health_assessment['recommendations']:
            logger.info("  Recommendations:")
            for rec in health_assessment['recommendations']:
                logger.info(f"    - {rec}")
        logger.info("="*50)
    
    logger.info("\n[LIVE] Rendering Phase 1 Asset window. Focus window and press ANY KEY to exit.")
    cv2.imshow(window_name, display_img)
    
    # Wait for key press with timeout
    key = cv2.waitKey(0)
    cv2.destroyAllWindows()

def run_phase1_isolation(image_path, validate=True, show_quality=True, 
                         interactive=False, auto_tune=False, show_comparison=False,
                         color_mode='hybrid', skip_color=False, show_health=False):
    """
    Full pipeline with all improvements including hybrid color analysis
    """
    # Validate input
    if not os.path.exists(image_path):
        logger.error(f"File '{image_path}' does not exist.")
        return False
    
    try:
        logger.info(f"Loading image: {image_path}")
        img = cv2.imread(image_path)
        if img is None:
            logger.error(f"Could not read image format for {image_path}")
            return False
        
        img_h, img_w = img.shape[:2]
        screen_center = np.array([img_w / 2, img_h / 2])
        
        # Auto-tune parameters if requested
        if auto_tune and tune_parameters is not None:
            logger.info("Auto-tuning parameters...")
            best_params = tune_parameters(img)
            logger.info(f"Using tuned parameters: {best_params}")
        
        # Pre-process edges with adaptive enhancement
        logger.info("Applying adaptive edge enhancement")
        with timer("Edge enhancement", logger):
            enhanced_img = amplify_leaf_edges(img)
        
        # Load models
        logger.info("Loading Core Weights (YOLOv8 + SAM 2)...")
        with timer("Model loading", logger):
            try:
                yolo_model = YOLO("yolov8n.pt")
                sam_model = SAM("sam2.1_t.pt")
            except Exception as e:
                logger.error(f"Failed to load models: {e}")
                return False
        
        # Phase 1: Guided YOLO Scan
        logger.info("Phase 1: Running foreground scanning loops...")
        with timer("YOLO inference", logger):
            try:
                yolo_results = yolo_model.predict(source=enhanced_img, conf=0.25, verbose=False)[0]
            except Exception as e:
                logger.error(f"YOLO inference failed: {e}")
                return False
        
        best_box = None
        if yolo_results.boxes is not None and len(yolo_results.boxes) > 0:
            logger.info(f"Found {len(yolo_results.boxes)} bounding box(es), selecting best...")
            best_box = select_best_box(yolo_results.boxes, screen_center, img.shape)
        else:
            logger.warning("No bounding boxes found by YOLO")
        
        # Phase 2: Try SAM with fallback
        logger.info("Phase 2: Running segmentation with fallback...")
        with timer("Segmentation", logger):
            # Use the new try_sam_with_fallback function
            mask_resized, sam_succeeded = try_sam_with_fallback(
                img, sam_model, enhanced_img, best_box, img_w, img_h, screen_center
            )
            
            if mask_resized is None:
                logger.error("All segmentation methods failed")
                return False
            
            if sam_succeeded:
                logger.info("SAM segmentation succeeded")
            else:
                logger.info("Fallback segmentation used")
        
        # -------------------------------------------------------------
        # PHASE 1 FEATURE ISOLATION CORE
        # -------------------------------------------------------------
        logger.info("Executing Phase 1: Isolation and matrix cropping calculations...")
        
        # Isolate and crop the leaf (includes mask refinement)
        cropped_isolated_leaf = isolate_leaf(img, mask_resized)
        
        # Interactive refinement if requested
        if interactive and interactive_refinement is not None:
            logger.info("Starting interactive refinement...")
            refined_mask = interactive_refinement(img, mask_resized)
            if refined_mask is not None:
                mask_resized = refined_mask
                # Re-isolate with refined mask
                cropped_isolated_leaf = isolate_leaf(img, mask_resized)
                logger.info("Interactive refinement applied")
        
        # Validate the result
        validation_info = None
        quality_score = None
        
        if validate:
            logger.info("Validating leaf isolation...")
            with timer("Validation", logger):
                try:
                    confidence, checks, passed = validate_leaf_isolation(
                        cropped_isolated_leaf, mask_resized, img
                    )
                    validation_info = get_validation_summary(confidence, checks, passed)
                except Exception as e:
                    logger.warning(f"Validation failed: {e}")
                    validation_info = None
        
        if show_quality:
            logger.info("Calculating quality score...")
            with timer("Quality scoring", logger):
                try:
                    quality_score, breakdown = calculate_quality_score(
                        cropped_isolated_leaf, mask_resized, img
                    )
                    grade, label = get_quality_grade(quality_score)
                    logger.info(f"Quality Score: {quality_score:.1%} ({grade}) - {label}")
                    for key, value in breakdown.items():
                        if key != 'error':
                            logger.info(f"  {key}: {value:.2%}")
                except Exception as e:
                    logger.warning(f"Quality scoring failed: {e}")
                    quality_score = None
        
        # -------------------------------------------------------------
        # HYBRID COLOR ANALYSIS
        # -------------------------------------------------------------
        color_results = None
        health_assessment = None
        
        if not skip_color and COLOR_ANALYSIS_AVAILABLE:
            logger.info(f"Performing hybrid color analysis (mode: {color_mode})...")
            with timer("Color analysis", logger):
                try:
                    # Initialize color analyzer with default config
                    color_config = {
                        'COLOR_ANALYSIS': {
                            'mode': color_mode,
                            'sample_ratio': 0.15,
                            'min_pixels_for_clustering': 500,
                            'max_clusters': 7,
                            'min_clusters': 3,
                            'adaptive_clustering': True,
                            'color_space': 'RGB',
                            'cache_results': True,
                            'use_minibatch': True,
                            'batch_size': 500
                        }
                    }
                    
                    color_analyzer = HybridColorAnalyzer(color_config)
                    
                    # Run analysis
                    color_results = color_analyzer.analyze(
                        img,  # Original image (BGR)
                        mask_resized,
                        return_visualization=show_comparison
                    )
                    
                    # Check for errors
                    if 'error' in color_results:
                        logger.warning(f"Color analysis error: {color_results['error']}")
                        color_results = None
                    else:
                        logger.info(f"Color analysis complete - Mode: {color_results.get('analysis_mode', 'unknown')}")
                        
                        # Get health assessment if requested
                        if show_health or color_mode == 'detailed':
                            health_assessment = color_analyzer.get_health_assessment(color_results)
                            if 'error' not in health_assessment:
                                logger.info(f"Health score: {health_assessment['health_score']:.1f}/100 - {health_assessment['category']}")
                            else:
                                health_assessment = None
                
                except Exception as e:
                    logger.warning(f"Color analysis failed: {e}")
                    color_results = None
                    health_assessment = None
        
        elif not COLOR_ANALYSIS_AVAILABLE:
            logger.warning("Color analysis module not available - install scikit-learn")
        
        # Display result with all information
        display_result(
            cropped_isolated_leaf, 
            validation_info, 
            quality_score, 
            img, 
            mask_resized, 
            show_comparison,
            color_results,
            health_assessment
        )
        
        logger.info("[LIVE] Pipeline execution terminated cleanly.")
        return True
        
    except Exception as e:
        logger.error(f"Unexpected error in pipeline: {e}", exc_info=True)
        try:
            cv2.destroyAllWindows()
        except:
            pass
        return False

if __name__ == "__main__":
    # Add torch import for tensor checking
    try:
        import torch
    except ImportError:
        torch = None
    
    parser = argparse.ArgumentParser(
        description="Full Leaf Isolation Pipeline with All Features + Color Analysis",
        epilog="Example: python main.py path/to/leaf.jpg --debug --interactive --color-health"
    )
    parser.add_argument("image_path", type=str, help="Absolute or relative path to the image file")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--no-validate", action="store_true", help="Skip validation")
    parser.add_argument("--no-quality", action="store_true", help="Skip quality scoring")
    parser.add_argument("--interactive", action="store_true", help="Enable interactive mask refinement")
    parser.add_argument("--auto-tune", action="store_true", help="Auto-tune parameters")
    parser.add_argument("--compare", action="store_true", help="Show before/after comparison")
    
    # Color analysis arguments
    parser.add_argument("--color-mode", type=str, choices=['fast', 'hybrid', 'detailed'],
                       default='hybrid', help="Color analysis mode (default: hybrid)")
    parser.add_argument("--no-color", action="store_true", help="Skip color analysis")
    parser.add_argument("--color-health", action="store_true", help="Generate health assessment")
    
    args = parser.parse_args()
    
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Check for color analysis dependencies
    if not args.no_color and not COLOR_ANALYSIS_AVAILABLE:
        logger.warning("Color analysis requires scikit-learn. Install with: pip install scikit-learn")
    
    success = run_phase1_isolation(
        image_path=args.image_path,
        validate=not args.no_validate,
        show_quality=not args.no_quality,
        interactive=args.interactive,
        auto_tune=args.auto_tune,
        show_comparison=args.compare,
        color_mode=args.color_mode,
        skip_color=args.no_color,
        show_health=args.color_health
    )
    sys.exit(0 if success else 1)
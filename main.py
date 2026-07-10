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
import time  # <-- ADD THIS IMPORT

from utils.logger import setup_logger, get_logger
from utils.helpers import timer
from processing.edge_enhancement import amplify_leaf_edges
from processing.box_selector import select_best_box
from processing.mask_extractor import extract_leaf_mask
from processing.isolator import isolate_leaf, get_leaf_bounding_box
from processing.validation import validate_leaf_isolation, get_validation_summary
from processing.quality_score import calculate_quality_score, get_quality_grade
from processing.background_subtraction import try_sam_with_fallback

# Import UI module (REPLACE the old result_comparison import)
try:
    from ui.leaf_ui import LeafUI, show_before_after
    UI_AVAILABLE = True
except ImportError:
    LeafUI = None
    show_before_after = None
    UI_AVAILABLE = False

# Optional imports with fallback
try:
    from processing.interactive_refinement import interactive_refinement
except ImportError:
    interactive_refinement = None

try:
    from processing.parameter_tuner import tune_parameters
except ImportError:
    tune_parameters = None

# Import color analyzer
try:
    from processing.color_analyzer import HybridColorAnalyzer, analyze_leaf_color
    COLOR_ANALYSIS_AVAILABLE = True
except ImportError:
    HybridColorAnalyzer = None
    analyze_leaf_color = None
    COLOR_ANALYSIS_AVAILABLE = False

logger = get_logger()


# ============================================================
# NEW FUNCTION: Log results (separated from display)
# ============================================================
def log_results(validation_info, quality_score, color_results, health_assessment):
    """
    Log all results to console.
    Separated from display logic for cleaner separation.
    """
    # Log validation info
    if validation_info:
        summary, details = validation_info
        logger.info("\n" + "="*50)
        logger.info("VALIDATION RESULTS:")
        logger.info(summary)
        for detail in details:
            logger.info(detail)
        logger.info("="*50)
    
    # Log quality score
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
    
    # Log health assessment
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


# ============================================================
# NEW FUNCTION: Display results using UI module
# ============================================================
def display_results(cropped_isolated_leaf, validation_info=None, quality_score=None, 
                   original_img=None, mask=None, show_comparison=False,
                   color_results=None, health_assessment=None, 
                   processing_time=None, theme='dark',
                   phase_results=None, mask_levels=None):
    """
    Display results using the new UI module.
    """
    # First, log all results to console
    log_results(validation_info, quality_score, color_results, health_assessment)
    
    # Check if UI is available
    if not UI_AVAILABLE:
        # Fallback to simple OpenCV display
        logger.warning("UI module not available. Using fallback display.")
        cv2.imshow("Isolated Leaf", cropped_isolated_leaf)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return
    
    # Use the new UI
    try:
        if show_comparison and original_img is not None and mask is not None:
            # Show the full dashboard with comparison
            show_before_after(
                original_img, 
                cropped_isolated_leaf, 
                mask,
                quality_score=quality_score,
                color_results=color_results,
                health_assessment=health_assessment,
                processing_time=processing_time,
                theme=theme,
                phase_results=phase_results,
                mask_levels=mask_levels
            )
        else:
            # Show just the isolated leaf with a simple UI
            ui = LeafUI(theme=theme)
            
            # Create a simple dashboard with just the isolated leaf
            dashboard = ui.create_dashboard(
                original_img if original_img is not None else cropped_isolated_leaf,
                cropped_isolated_leaf,
                mask if mask is not None else np.ones_like(cropped_isolated_leaf[:,:,0], dtype=np.uint8) * 255,
                quality_score=quality_score,
                color_results=color_results,
                health_assessment=health_assessment,
                processing_time=processing_time,
                phase_results=phase_results,
                mask_levels=mask_levels
            )
            
            ui.show_dashboard(dashboard)
            
    except Exception as e:
        logger.error(f"Error displaying with UI: {e}")
        import traceback
        traceback.print_exc()
        # Fallback to simple display
        cv2.imshow("Isolated Leaf", cropped_isolated_leaf)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_phase1_isolation(image_path, validate=True, show_quality=True, 
                         interactive=False, auto_tune=False, show_comparison=False,
                         color_mode='hybrid', skip_color=False, show_health=False,
                         theme='dark'):
    """
    Full pipeline with all improvements including hybrid color analysis.
    """
    # Start timing
    start_time = time.time()  # <-- ADD THIS
    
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
        yolo_success = False  # <-- ADD THIS for tracking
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
            yolo_success = True  # <-- ADD THIS
        else:
            logger.warning("No bounding boxes found by YOLO")
        
        # Phase 2: Try SAM with fallback
        logger.info("Phase 2: Running segmentation with fallback...")
        sam_succeeded = False  # <-- ADD THIS for tracking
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
        
        # Track if refinement was applied
        refinement_applied = False  # <-- ADD THIS
        
        # Interactive refinement if requested
        if interactive and interactive_refinement is not None:
            logger.info("Starting interactive refinement...")
            refined_mask = interactive_refinement(img, mask_resized)
            if refined_mask is not None:
                mask_resized = refined_mask
                # Re-isolate with refined mask
                cropped_isolated_leaf = isolate_leaf(img, mask_resized)
                refinement_applied = True  # <-- ADD THIS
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
        
        # ============================================================
        # NEW: Collect phase results for UI
        # ============================================================
        phase_results = {
            'yolo_status': 'Success' if yolo_success else 'No Box Found',
            'sam_status': 'Success' if sam_succeeded else 'Fallback Used',
            'mask_status': 'Extracted',
            'edge_status': 'Applied',
            'refinement_status': 'Applied' if refinement_applied else 'Skipped',
            'total_time': time.time() - start_time
        }
        
        # ============================================================
        # NEW: Collect mask levels (if available)
        # Note: You'll need to modify mask_extractor.py to return 
        # intermediate thresholds. For now, this is a placeholder.
        # ============================================================
        mask_levels = {
            'levels': [],  # Will be populated if mask_extractor returns them
            'labels': [],
            'best_threshold': '0.5',
            'area_ratio': np.sum(mask_resized > 127) / (img.shape[0] * img.shape[1]) * 100
        }
        
        # Calculate total processing time
        processing_time = time.time() - start_time
        logger.info(f"Total processing time: {processing_time:.2f} seconds")
        
        # ============================================================
        # MODIFIED: Display result with all information
        # ============================================================
        display_results(
            cropped_isolated_leaf, 
            validation_info, 
            quality_score, 
            img, 
            mask_resized, 
            show_comparison,
            color_results,
            health_assessment,
            processing_time,
            theme,
            phase_results,
            mask_levels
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
    
    # UI theme argument  # <-- ADD THIS
    parser.add_argument("--theme", type=str, choices=['dark', 'light', 'nature'],
                       default='dark', help="UI theme (default: dark)")
    
    args = parser.parse_args()
    
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Check for color analysis dependencies
    if not args.no_color and not COLOR_ANALYSIS_AVAILABLE:
        logger.warning("Color analysis requires scikit-learn. Install with: pip install scikit-learn")
    
    # Check for UI dependencies  # <-- ADD THIS
    if args.compare and not UI_AVAILABLE:
        logger.warning("UI module not available. Make sure ui/leaf_ui.py exists.")
    
    success = run_phase1_isolation(
        image_path=args.image_path,
        validate=not args.no_validate,
        show_quality=not args.no_quality,
        interactive=args.interactive,
        auto_tune=args.auto_tune,
        show_comparison=args.compare,
        color_mode=args.color_mode,
        skip_color=args.no_color,
        show_health=args.color_health,
        theme=args.theme  # <-- ADD THIS
    )
    sys.exit(0 if success else 1)
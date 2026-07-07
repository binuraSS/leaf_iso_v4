"""
Image processing modules for leaf isolation
"""

from .edge_enhancement import amplify_leaf_edges
from .box_selector import select_best_box, LEAF_CLASSES
from .mask_extractor import extract_leaf_mask
from .isolator import isolate_leaf, get_leaf_bounding_box
from .mask_refinement import refine_mask, fill_mask_holes, smooth_mask_edges
from .validation import validate_leaf_isolation, get_validation_summary
from .quality_score import calculate_quality_score, get_quality_grade
from .background_subtraction import background_subtraction_fallback, try_sam_with_fallback
from .interactive_refinement import interactive_refinement, quick_refine_mask

# Only import if files exist
try:
    from .parameter_tuner import tune_parameters, auto_tune_pipeline
except ImportError:
    tune_parameters = None
    auto_tune_pipeline = None

try:
    from .result_comparison import compare_results, display_comparison, show_before_after
except ImportError:
    compare_results = None
    display_comparison = None
    show_before_after = None

__all__ = [
    'amplify_leaf_edges',
    'select_best_box',
    'LEAF_CLASSES',
    'extract_leaf_mask',
    'isolate_leaf',
    'get_leaf_bounding_box',
    'refine_mask',
    'fill_mask_holes',
    'smooth_mask_edges',
    'validate_leaf_isolation',
    'get_validation_summary',
    'calculate_quality_score',
    'get_quality_grade',
    'background_subtraction_fallback',
    'try_sam_with_fallback',
    'interactive_refinement',
    'quick_refine_mask',
    'tune_parameters',
    'auto_tune_pipeline',
    'compare_results',
    'display_comparison',
    'show_before_after'
]
# test_imports.py
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    print("Testing imports...")
    
    from processing.edge_enhancement import amplify_leaf_edges
    print("✓ edge_enhancement")
    
    from processing.box_selector import select_best_box
    print("✓ box_selector")
    
    from processing.mask_extractor import extract_leaf_mask
    print("✓ mask_extractor")
    
    from processing.isolator import isolate_leaf
    print("✓ isolator")
    
    from processing.mask_refinement import refine_mask
    print("✓ mask_refinement")
    
    from processing.validation import validate_leaf_isolation
    print("✓ validation")
    
    from processing.quality_score import calculate_quality_score
    print("✓ quality_score")
    
    from processing.background_subtraction import try_sam_with_fallback
    print("✓ background_subtraction")
    
    from processing.interactive_refinement import interactive_refinement
    print("✓ interactive_refinement")
    
    from processing.parameter_tuner import tune_parameters
    print("✓ parameter_tuner")
    
    from processing.result_comparison import compare_results
    print("✓ result_comparison")
    
    print("\n✅ All imports successful!")
    
except ImportError as e:
    print(f"\n❌ Import error: {e}")
    sys.exit(1)
except Exception as e:
    print(f"\n❌ Unexpected error: {e}")
    sys.exit(1)
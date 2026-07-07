"""
Leaf Isolation Pipeline - A modular system for isolating leaves from background
using YOLOv8 and SAM 2.1.
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from .main import run_phase1_isolation
from .models.model_manager import ModelManager
from .processing.box_selector import BoxSelector
from .processing.mask_extractor import MaskExtractor
from .processing.isolator import LeafIsolator
from .processing.edge_enhancement import preprocess_image

__all__ = [
    'run_phase1_isolation',
    'ModelManager',
    'BoxSelector',
    'MaskExtractor',
    'LeafIsolator',
    'preprocess_image'
]
"""
Configuration management for the leaf isolation pipeline
"""

import os
import json
from pathlib import Path
from typing import Dict, Any, Optional

class Config:
    """Central configuration for the pipeline"""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration with defaults"""
        
        # Model paths
        self.MODELS = {
            'yolo': 'yolov8n.pt',
            'sam': 'sam2.1_t.pt',
            'yolo_conf': 0.25,
            'sam_imgsz': 1024
        }
        
        # Image processing
        self.PROCESSING = {
            'gaussian_sigma': 5,
            'sharpening_strength': 1.5,
            'use_clahe': False,
            'clahe_clip': 2.0,
            'clahe_grid': 8
        }
        
        # Mask extraction
        self.MASK_EXTRACTION = {
            'min_area_ratio': 0.01,
            'coherence_threshold': 0.5,
            'thresholds': [0.5, 0.4, 0.6],
            'fallback_center_ratio': 0.25  # Quarter of image dimensions for fallback
        }
        
        # Box selection weights
        self.BOX_SELECTION = {
            'weights': {
                'area': 0.35,
                'distance': 0.25,
                'aspect': 0.25,
                'confidence': 0.15
            },
            'min_area_ratio': 0.01,
            'aspect_range': (0.5, 3.0),
            'ideal_aspect': 1.5
        }
        
        # Display settings
        self.DISPLAY = {
            'window_name': 'Phase 1 Asset Deployment Window',
            'max_width': 1000,
            'max_height': 700,
            'fallback_width': 800,
            'fallback_height': 600
        }
        
        # Output settings
        self.OUTPUT = {
            'save_images': False,  # Disabled in Sprint 1
            'output_dir': 'outputs',
            'save_format': 'png',
            'save_metadata': False,
            'save_overlay': False
        }
        
        # Logging
        self.LOGGING = {
            'level': 'INFO',
            'format': '%(asctime)s - %(levelname)s - %(message)s',
            'datefmt': '%Y-%m-%d %H:%M:%S'
        }
        
        # Performance
        self.PERFORMANCE = {
            'device': 'auto',  # 'auto', 'cuda', 'cpu'
            'batch_size': 1,
            'num_workers': 0
        }
        
        # Load custom config if provided
        if config_path and os.path.exists(config_path):
            self.load_config(config_path)
    
    def load_config(self, config_path: str):
        """Load configuration from JSON or YAML file"""
        try:
            with open(config_path, 'r') as f:
                if config_path.endswith('.json'):
                    config_data = json.load(f)
                elif config_path.endswith('.yaml') or config_path.endswith('.yml'):
                    import yaml
                    config_data = yaml.safe_load(f)
                else:
                    raise ValueError(f"Unsupported config format: {config_path}")
                
                self._update_from_dict(config_data)
                
        except Exception as e:
            print(f"Warning: Failed to load config from {config_path}: {e}")
    
    def _update_from_dict(self, data: Dict[str, Any]):
        """Update configuration from dictionary"""
        for key, value in data.items():
            if hasattr(self, key):
                current = getattr(self, key)
                if isinstance(current, dict) and isinstance(value, dict):
                    current.update(value)
                else:
                    setattr(self, key, value)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return {
            'MODELS': self.MODELS,
            'PROCESSING': self.PROCESSING,
            'MASK_EXTRACTION': self.MASK_EXTRACTION,
            'BOX_SELECTION': self.BOX_SELECTION,
            'DISPLAY': self.DISPLAY,
            'OUTPUT': self.OUTPUT,
            'LOGGING': self.LOGGING,
            'PERFORMANCE': self.PERFORMANCE
        }
    
    def save_config(self, config_path: str):
        """Save current configuration to file"""
        try:
            with open(config_path, 'w') as f:
                if config_path.endswith('.json'):
                    json.dump(self.to_dict(), f, indent=2)
                elif config_path.endswith('.yaml') or config_path.endswith('.yml'):
                    import yaml
                    yaml.dump(self.to_dict(), f, default_flow_style=False)
                else:
                    raise ValueError(f"Unsupported config format: {config_path}")
        except Exception as e:
            print(f"Warning: Failed to save config to {config_path}: {e}")
    
    @classmethod
    def get_default_config(cls) -> 'Config':
        """Get default configuration"""
        return cls()

# Global config instance
default_config = Config()

# Helper functions for quick access
def get_config(config_path: Optional[str] = None) -> Config:
    """Get configuration instance"""
    return Config(config_path) if config_path else default_config
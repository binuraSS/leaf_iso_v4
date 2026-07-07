import logging
import sys
from datetime import datetime

def setup_logger(debug=False):
    """Setup and configure logger"""
    level = logging.DEBUG if debug else logging.INFO
    
    # Create logger
    logger = logging.getLogger('leaf_isolation')
    logger.setLevel(level)
    
    # Remove existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)
    
    logger.addHandler(console_handler)
    return logger

def get_logger():
    """Get the logger instance"""
    return logging.getLogger('leaf_isolation')
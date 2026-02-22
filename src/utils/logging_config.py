"""
Logging Configuration Utility
=============================

Provides centralized logging setup for all project modules.
Uses both standard Python logging and Loguru for richer output.
"""

import logging
import sys
from loguru import logger
from pathlib import Path


def setup_logging(name: str = "secure_fl", level: str = "INFO", log_file: str = "logs/app.log"):
    """
    Configure both standard logging and Loguru logger.
    
    Args:
        name (str): Logger name (default: 'secure_fl')
        level (str): Logging level (default: 'INFO')
        log_file (str): Path to log file (default: 'logs/app.log')

    Returns:
        logging.Logger: Configured standard logger
    """
    # Ensure log directory exists
    log_path = Path(log_file).parent
    log_path.mkdir(parents=True, exist_ok=True)

    # --- Standard Logging ---
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, mode='a', encoding='utf-8')
        ]
    )

    # --- Loguru Setup ---
    logger.remove()
    logger.add(sys.stderr, level=level.upper(), colorize=True,
               format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | {message}")
    logger.add(log_file, rotation="10 MB", retention="5 days", level=level.upper())

    return logging.getLogger(name)

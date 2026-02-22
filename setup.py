"""
Setup script for Secure AI-Federated Learning for Fraud Detection
================================================================

This script handles the installation of the federated learning
fraud detection package and its dependencies.

Usage:
    pip install -e .                    # Development installation
    python setup.py install            # Standard installation
    python setup.py develop            # Development mode
"""

from setuptools import setup, find_packages
import os

# Read long description from README
long_description = ""
if os.path.exists("README.md"):
    with open("README.md", "r", encoding="utf-8") as fh:
        long_description = fh.read()

# Read requirements from requirements.txt
requirements = []
if os.path.exists("requirements.txt"):
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="secure-fl-fraud-detection",
    version="1.0.0",
    author="SDM College Team",
    author_email="your.email@sdmcet.ac.in",
    description="Secure AI-Federated Learning for Fraud Detection in Banking",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/secure-fl-fraud-detection",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
            "sphinx>=4.0.0",
        ],
        "gpu": [
            # CUDA builds are not PyPI-compliant specifiers, so users must install manually.
            # Example: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu117
            "torch>=1.13.0",
            "torchvision>=0.14.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "fl-server=run_server:main",
            "fl-client=run_client:main",
        ],
    },
    include_package_data=True,
    package_data={
        "secure_fl_fraud_detection": [
            "config/*.yaml",
            "data/sample_data.csv",
        ],
    },
)

"""
Setup script for Speech Emotion Recognition package
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README for long description
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

setup(
    name="speech-emotion-recognition",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="CNN-based Speech Emotion Recognition using RAVDESS dataset",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/speaker-emotion-detection",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Sound/Audio :: Analysis",
    ],
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "librosa>=0.10.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "tensorboard>=2.14.0",
        "soundfile>=0.12.0",
        "audioread>=3.0.0",
        "tqdm>=4.65.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.0.0",
        ],
        "deployment": [
            "streamlit>=1.28.0",
            "huggingface_hub>=0.19.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "ser-train=models.train_v2:main",
            "ser-evaluate=models.evaluate_v2:main",
            "ser-prepare=data.prepare_data:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.json", "*.yaml", "*.yml"],
    },
    keywords=[
        "speech",
        "emotion",
        "recognition",
        "deep-learning",
        "pytorch",
        "cnn",
        "audio",
        "ravdess",
    ],
    project_urls={
        "Bug Reports": "https://github.com/yourusername/speaker-emotion-detection/issues",
        "Source": "https://github.com/yourusername/speaker-emotion-detection",
        "Documentation": "https://github.com/yourusername/speaker-emotion-detection#readme",
    },
)

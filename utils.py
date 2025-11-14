"""
Utility functions for Speech Emotion Recognition
"""

import torch
import numpy as np
from pathlib import Path
import json

def count_parameters(model):
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_config(config, save_path):
    """Save configuration to JSON"""
    with open(save_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"✓ Config saved to {save_path}")

def load_config(config_path):
    """Load configuration from JSON"""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config

def check_gpu():
    """Check GPU availability and print info"""
    if torch.cuda.is_available():
        print("=" * 60)
        print("GPU Information")
        print("=" * 60)
        print(f"CUDA Available: Yes")
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print("=" * 60)
        return True
    else:
        print("CUDA not available. Using CPU.")
        return False

def get_emotion_name(idx):
    """Convert emotion index to name"""
    emotions = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    return emotions[idx] if 0 <= idx < len(emotions) else 'unknown'

def print_dataset_info(data_dir):
    """Print information about processed dataset"""
    data_dir = Path(data_dir)
    
    features_path = data_dir / "features.npy"
    labels_path = data_dir / "labels.npy"
    metadata_path = data_dir / "metadata.csv"
    
    if not features_path.exists():
        print(f"Dataset not found at {data_dir}")
        return
    
    features = np.load(features_path)
    labels = np.load(labels_path)
    
    print("=" * 60)
    print("Dataset Information")
    print("=" * 60)
    print(f"Features shape: {features.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Total samples: {len(labels)}")
    print(f"\nFeature statistics:")
    print(f"  Mean: {features.mean():.4f}")
    print(f"  Std: {features.std():.4f}")
    print(f"  Min: {features.min():.4f}")
    print(f"  Max: {features.max():.4f}")
    
    print(f"\nClass distribution:")
    emotions = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
    for idx, emotion in enumerate(emotions):
        count = np.sum(labels == idx)
        percentage = count / len(labels) * 100
        print(f"  {emotion:12s}: {count:4d} ({percentage:5.2f}%)")
    
    print("=" * 60)

if __name__ == "__main__":
    # Check GPU
    check_gpu()
    
    # Print dataset info
    print_dataset_info("data/processed")

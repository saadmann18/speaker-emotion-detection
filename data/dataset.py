"""
PyTorch Dataset class for Speech Emotion Recognition
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.model_selection import train_test_split
from pathlib import Path

class EmotionDataset(Dataset):
    """PyTorch Dataset for emotion recognition"""
    
    def __init__(self, features, labels, transform=None):
        """
        Args:
            features: numpy array of shape (N, 143, 128)
            labels: numpy array of shape (N,)
            transform: optional transform to apply
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        self.transform = transform
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        feature = self.features[idx]
        label = self.labels[idx]
        
        # Add channel dimension: (143, 128) -> (1, 143, 128)
        feature = feature.unsqueeze(0)
        
        if self.transform:
            feature = self.transform(feature)
        
        return feature, label

def load_data(data_dir, test_size=0.15, val_size=0.15, random_state=42):
    """
    Load and split dataset into train/val/test
    
    Args:
        data_dir: directory containing processed data
        test_size: proportion for test set
        val_size: proportion for validation set (from remaining data)
        random_state: random seed
    
    Returns:
        train_dataset, val_dataset, test_dataset
    """
    data_dir = Path(data_dir)
    
    # Load processed data
    features = np.load(data_dir / "features.npy")
    labels = np.load(data_dir / "labels.npy")
    
    print(f"Loaded dataset: {features.shape}")
    
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        features, labels, 
        test_size=test_size, 
        random_state=random_state,
        stratify=labels
    )
    
    # Second split: separate train and validation
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size_adjusted,
        random_state=random_state,
        stratify=y_temp
    )
    
    print(f"Train set: {X_train.shape}")
    print(f"Val set: {X_val.shape}")
    print(f"Test set: {X_test.shape}")
    
    # Create datasets
    train_dataset = EmotionDataset(X_train, y_train)
    val_dataset = EmotionDataset(X_val, y_val)
    test_dataset = EmotionDataset(X_test, y_test)
    
    return train_dataset, val_dataset, test_dataset

def create_dataloaders(train_dataset, val_dataset, test_dataset, batch_size=16, num_workers=4):
    """
    Create DataLoaders for training
    
    Args:
        train_dataset, val_dataset, test_dataset: PyTorch datasets
        batch_size: batch size for training
        num_workers: number of workers for data loading
    
    Returns:
        train_loader, val_loader, test_loader
    """
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader

def get_class_weights(labels, num_classes=8):
    """
    Calculate class weights for handling imbalanced data
    
    Args:
        labels: numpy array of labels
        num_classes: number of emotion classes
    
    Returns:
        torch tensor of class weights
    """
    class_counts = np.bincount(labels, minlength=num_classes)
    total_samples = len(labels)
    
    # Calculate weights: inverse of frequency
    weights = total_samples / (num_classes * class_counts)
    
    return torch.FloatTensor(weights)

if __name__ == "__main__":
    # Test dataset loading
    data_dir = Path(__file__).parent / "processed"
    
    if data_dir.exists():
        train_ds, val_ds, test_ds = load_data(data_dir)
        print(f"\n✓ Dataset loaded successfully!")
        print(f"Sample feature shape: {train_ds[0][0].shape}")
        print(f"Sample label: {train_ds[0][1]}")
        
        # Test dataloader
        train_loader, val_loader, test_loader = create_dataloaders(
            train_ds, val_ds, test_ds, batch_size=16
        )
        
        batch_features, batch_labels = next(iter(train_loader))
        print(f"\nBatch features shape: {batch_features.shape}")
        print(f"Batch labels shape: {batch_labels.shape}")
    else:
        print(f"Processed data not found at {data_dir}")
        print("Run prepare_data.py first!")

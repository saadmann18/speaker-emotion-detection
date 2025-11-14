"""
Data Augmentation for Audio Features
"""

import numpy as np
import torch

class AudioAugmentation:
    """Audio feature augmentation techniques"""
    
    def __init__(self, prob=0.5):
        self.prob = prob
    
    def time_mask(self, features, max_mask_size=20):
        """Mask random time steps (SpecAugment)"""
        if np.random.random() > self.prob:
            return features
        
        _, time_steps = features.shape
        mask_size = np.random.randint(1, min(max_mask_size, time_steps // 4))
        mask_start = np.random.randint(0, time_steps - mask_size)
        
        features_aug = features.copy()
        features_aug[:, mask_start:mask_start + mask_size] = 0
        return features_aug
    
    def freq_mask(self, features, max_mask_size=20):
        """Mask random frequency bins (SpecAugment)"""
        if np.random.random() > self.prob:
            return features
        
        freq_bins, _ = features.shape
        mask_size = np.random.randint(1, min(max_mask_size, freq_bins // 4))
        mask_start = np.random.randint(0, freq_bins - mask_size)
        
        features_aug = features.copy()
        features_aug[mask_start:mask_start + mask_size, :] = 0
        return features_aug
    
    def add_noise(self, features, noise_factor=0.005):
        """Add Gaussian noise"""
        if np.random.random() > self.prob:
            return features
        
        noise = np.random.randn(*features.shape) * noise_factor
        return features + noise
    
    def time_shift(self, features, max_shift=10):
        """Shift features in time"""
        if np.random.random() > self.prob:
            return features
        
        shift = np.random.randint(-max_shift, max_shift)
        return np.roll(features, shift, axis=1)
    
    def mixup(self, features1, features2, alpha=0.2):
        """Mixup augmentation between two samples"""
        if np.random.random() > self.prob:
            return features1
        
        lam = np.random.beta(alpha, alpha)
        return lam * features1 + (1 - lam) * features2
    
    def __call__(self, features):
        """Apply random augmentations"""
        features = self.time_mask(features)
        features = self.freq_mask(features)
        features = self.add_noise(features)
        features = self.time_shift(features)
        return features

class AugmentedDataset(torch.utils.data.Dataset):
    """Dataset wrapper with augmentation"""
    
    def __init__(self, base_dataset, augmentation=None, apply_aug=True):
        self.base_dataset = base_dataset
        self.augmentation = augmentation if augmentation else AudioAugmentation(prob=0.5)
        self.apply_aug = apply_aug
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        features, label = self.base_dataset[idx]
        
        # Remove channel dimension for augmentation
        features_np = features.squeeze(0).numpy()
        
        # Apply augmentation only during training
        if self.apply_aug:
            features_np = self.augmentation(features_np)
        
        # Add channel dimension back
        features = torch.FloatTensor(features_np).unsqueeze(0)
        
        return features, label

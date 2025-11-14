"""
CNN Architecture for Speech Emotion Recognition
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class EmotionCNN(nn.Module):
    """
    Convolutional Neural Network for emotion classification from audio features
    
    Architecture:
    - 3 Convolutional blocks (Conv -> ReLU -> MaxPool -> Dropout)
    - Global Average Pooling
    - 2 Fully-connected layers
    """
    
    def __init__(self, num_classes=8, dropout_rate=0.3):
        super(EmotionCNN, self).__init__()
        
        # Convolutional Block 1
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=5,
            stride=1,
            padding=2
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(kernel_size=4, stride=4)
        self.dropout1 = nn.Dropout2d(dropout_rate)
        
        # Convolutional Block 2
        self.conv2 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=5,
            stride=1,
            padding=2
        )
        self.bn2 = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(kernel_size=4, stride=4)
        self.dropout2 = nn.Dropout2d(dropout_rate)
        
        # Convolutional Block 3
        self.conv3 = nn.Conv2d(
            in_channels=128,
            out_channels=256,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.bn3 = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout2d(dropout_rate)
        
        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Fully Connected Layers
        self.fc1 = nn.Linear(256, 128)
        self.dropout_fc1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(128, num_classes)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, 1, 143, 128)
        
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        x = self.dropout2(x)
        
        # Block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool3(x)
        x = self.dropout3(x)
        
        # Global Average Pooling
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)  # Flatten
        
        # Fully Connected Layers
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout_fc1(x)
        x = self.fc2(x)
        
        return x
    
    def get_num_params(self):
        """Calculate total number of parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def test_model():
    """Test model architecture"""
    model = EmotionCNN(num_classes=8)
    
    # Test input
    batch_size = 4
    x = torch.randn(batch_size, 1, 143, 128)
    
    # Forward pass
    output = model(x)
    
    print("=" * 60)
    print("Model Architecture Test")
    print("=" * 60)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Total parameters: {model.get_num_params():,}")
    print("=" * 60)
    
    # Print model summary
    print("\nModel Summary:")
    print(model)

if __name__ == "__main__":
    test_model()

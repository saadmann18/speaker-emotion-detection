"""
Enhanced Training Script with All Improvements
- Better model architecture
- Data augmentation
- Enhanced features
- Optimized hyperparameters
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from pathlib import Path
import sys
from datetime import datetime
from tqdm import tqdm
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.emotion_cnn_v2 import ImprovedEmotionCNN
from data.dataset import load_data, create_dataloaders, get_class_weights
from data.augmentation import AugmentedDataset

# Emotion labels
EMOTIONS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

class Trainer:
    """Enhanced training manager"""
    
    def __init__(self, model, train_loader, val_loader, test_loader, 
                 criterion, optimizer, scheduler, device, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        
        # Mixed precision training
        self.scaler = GradScaler() if config['use_amp'] else None
        
        # TensorBoard
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_dir = Path(config['log_dir']) / f"v2_experiment_{timestamp}"
        self.writer = SummaryWriter(log_dir)
        print(f"TensorBoard logs: {log_dir}")
        
        # Training state
        self.current_epoch = 0
        self.best_val_acc = 0.0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        
        # Early stopping
        self.patience = config.get('patience', 20)
        self.patience_counter = 0
        self.early_stop = False
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1}/{self.config['epochs']}")
        
        for batch_idx, (features, labels) in enumerate(pbar):
            features, labels = features.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Mixed precision forward pass
            if self.config['use_amp']:
                with autocast():
                    outputs = self.model(features)
                    loss = self.criterion(outputs, labels)
                
                # Backward pass with scaling
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(features)
                loss = self.criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': running_loss / (batch_idx + 1),
                'acc': 100. * correct / total
            })
            
            # Log to TensorBoard (every 10 batches)
            if batch_idx % 10 == 0:
                step = self.current_epoch * len(self.train_loader) + batch_idx
                self.writer.add_scalar('Train/BatchLoss', loss.item(), step)
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, loader, phase='Val'):
        """Validate model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for features, labels in tqdm(loader, desc=f"{phase}", leave=False):
                features, labels = features.to(self.device), labels.to(self.device)
                
                outputs = self.model(features)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        epoch_loss = running_loss / len(loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc, np.array(all_preds), np.array(all_labels)
    
    def train(self):
        """Main training loop"""
        print("\n" + "=" * 70)
        print("Starting Enhanced Training (V2)")
        print("=" * 70)
        print(f"Device: {self.device}")
        print(f"Model parameters: {self.model.get_num_params():,}")
        print(f"Max epochs: {self.config['epochs']}")
        print(f"Batch size: {self.config['batch_size']}")
        print(f"Initial learning rate: {self.config['learning_rate']}")
        print(f"Mixed precision: {self.config['use_amp']}")
        print(f"Data augmentation: {self.config.get('use_augmentation', True)}")
        print(f"Early stopping patience: {self.patience} epochs")
        print(f"LR scheduler patience: {self.config.get('lr_patience', 7)} epochs")
        print("=" * 70 + "\n")
        
        for epoch in range(self.config['epochs']):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_acc = self.train_epoch()
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            
            # Validate
            val_loss, val_acc, val_preds, val_labels = self.validate(self.val_loader, 'Val')
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)
            
            # Log to TensorBoard
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/Val', val_acc, epoch)
            
            # Per-class accuracy
            for class_idx, emotion in enumerate(EMOTIONS):
                mask = val_labels == class_idx
                if mask.sum() > 0:
                    class_acc = (val_preds[mask] == val_labels[mask]).mean() * 100
                    self.writer.add_scalar(f'ClassAccuracy/{emotion}', class_acc, epoch)
            
            # Learning rate scheduling
            old_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler is not None:
                self.scheduler.step(val_loss)
                new_lr = self.optimizer.param_groups[0]['lr']
                if new_lr != old_lr:
                    print(f"  📉 Learning rate reduced: {old_lr:.6f} → {new_lr:.6f}")
            
            # Log learning rate
            self.writer.add_scalar('LearningRate', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Print epoch summary
            print(f"\nEpoch {epoch+1}/{self.config['epochs']}")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"  Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save best model (based on validation accuracy)
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.save_checkpoint('best_model_v2.pth')
                print(f"  ✓ New best model saved! (Val Acc: {val_acc:.2f}%)")
            else:
                self.patience_counter += 1
                print(f"  ⏳ No improvement for {self.patience_counter} epoch(s)")
            
            # Early stopping check
            if self.patience_counter >= self.patience:
                print(f"\n⚠ Early stopping triggered after {epoch+1} epochs")
                print(f"  No improvement for {self.patience} consecutive epochs")
                self.early_stop = True
                break
        
        print("\n" + "=" * 70)
        print("Training Complete!")
        print(f"Best Validation Accuracy: {self.best_val_acc:.2f}%")
        print("=" * 70)
        
        # Final test evaluation
        self.evaluate_test_set()
    
    def evaluate_test_set(self):
        """Evaluate on test set"""
        print("\nEvaluating on test set...")
        
        # Load best model
        checkpoint_path = Path(self.config['save_dir']) / 'best_model_v2.pth'
        if checkpoint_path.exists():
            checkpoint = torch.load(checkpoint_path)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        test_loss, test_acc, test_preds, test_labels = self.validate(self.test_loader, 'Test')
        
        print("\n" + "=" * 70)
        print("Test Set Results")
        print("=" * 70)
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_acc:.2f}%")
        print("\nPer-class Accuracy:")
        
        for class_idx, emotion in enumerate(EMOTIONS):
            mask = test_labels == class_idx
            if mask.sum() > 0:
                class_acc = (test_preds[mask] == test_labels[mask]).mean() * 100
                print(f"  {emotion:12s}: {class_acc:.2f}%")
        
        print("=" * 70)
        
        # Save test results
        results = {
            'test_loss': float(test_loss),
            'test_accuracy': float(test_acc),
            'predictions': test_preds.tolist(),
            'labels': test_labels.tolist()
        }
        
        results_path = Path(self.config['save_dir']) / 'test_results_v2.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✓ Test results saved to {results_path}")
    
    def save_checkpoint(self, filename):
        """Save model checkpoint"""
        save_dir = Path(self.config['save_dir'])
        save_dir.mkdir(exist_ok=True, parents=True)
        
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'config': self.config
        }
        
        torch.save(checkpoint, save_dir / filename)
    
    def close(self):
        """Close TensorBoard writer"""
        self.writer.close()

def main():
    """Main training function"""
    # Enhanced configuration
    config = {
        'data_dir': 'data/processed',
        'save_dir': 'results',
        'log_dir': 'runs',
        'batch_size': 24,  # Optimized for new model
        'learning_rate': 0.001,  # Conservative start
        'epochs': 150,  # More epochs for complex model
        'num_workers': 4,
        'use_amp': True,
        'use_augmentation': True,  # Enable data augmentation
        'patience': 20,  # More patience for complex model
        'lr_patience': 8,
        'lr_factor': 0.5,
        'weight_decay': 1e-4,
        'random_seed': 42
    }
    
    # Set random seed
    torch.manual_seed(config['random_seed'])
    np.random.seed(config['random_seed'])
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    
    # Load data
    print("\nLoading dataset...")
    train_dataset, val_dataset, test_dataset = load_data(config['data_dir'])
    
    # Apply augmentation to training set only
    if config['use_augmentation']:
        from data.augmentation import AugmentedDataset, AudioAugmentation
        augmentation = AudioAugmentation(prob=0.6)
        train_dataset = AugmentedDataset(train_dataset, augmentation, apply_aug=True)
        print("✓ Data augmentation enabled for training set")
    
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset,
        batch_size=config['batch_size'],
        num_workers=config['num_workers']
    )
    
    # Calculate class weights
    if config['use_augmentation']:
        labels = train_dataset.base_dataset.labels.numpy()
    else:
        labels = train_dataset.labels.numpy()
    
    class_weights = get_class_weights(labels, num_classes=8)
    print(f"\nClass weights: {class_weights}")
    
    # Model - Enhanced architecture
    model = ImprovedEmotionCNN(num_classes=8, dropout_rate=0.4)
    model = model.to(device)
    
    print(f"\n✓ Using Enhanced CNN with Residual Blocks and Attention")
    print(f"✓ Total parameters: {model.get_num_params():,}")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=0.1)
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=config['lr_factor'],
        patience=config['lr_patience'],
        min_lr=1e-6
    )
    
    print(f"\n📊 Training Configuration:")
    print(f"   Optimizer: AdamW with weight decay {config['weight_decay']}")
    print(f"   Loss: CrossEntropyLoss with label smoothing 0.1")
    print(f"   LR Scheduler: ReduceLROnPlateau")
    print(f"   Patience: {config['lr_patience']} epochs")
    print(f"   Reduction factor: {config['lr_factor']}x")
    
    # Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=config
    )
    
    # Train
    try:
        trainer.train()
    finally:
        trainer.close()
    
    print("\n✓ Training complete!")
    print(f"✓ Model saved to: {config['save_dir']}/best_model_v2.pth")
    print(f"✓ TensorBoard logs: {config['log_dir']}")
    print("\nTo view TensorBoard:")
    print(f"  tensorboard --logdir={config['log_dir']}")

if __name__ == "__main__":
    main()

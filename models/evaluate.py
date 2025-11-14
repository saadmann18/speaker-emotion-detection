"""
Model Evaluation and Visualization
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
from pathlib import Path
import json
import sys

sys.path.append(str(Path(__file__).parent.parent))

from models.emotion_cnn import EmotionCNN
from data.dataset import load_data, create_dataloaders

EMOTIONS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

def plot_confusion_matrix(y_true, y_pred, save_path):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=EMOTIONS,
        yticklabels=EMOTIONS,
        cbar_kws={'label': 'Count'}
    )
    plt.title('Confusion Matrix - Speech Emotion Recognition', fontsize=14, fontweight='bold')
    plt.ylabel('True Emotion', fontsize=12)
    plt.xlabel('Predicted Emotion', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix saved to {save_path}")
    plt.close()

def plot_per_class_accuracy(y_true, y_pred, save_path):
    """Plot per-class accuracy"""
    accuracies = []
    
    for class_idx, emotion in enumerate(EMOTIONS):
        mask = y_true == class_idx
        if mask.sum() > 0:
            class_acc = (y_pred[mask] == y_true[mask]).mean() * 100
            accuracies.append(class_acc)
        else:
            accuracies.append(0)
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(EMOTIONS, accuracies, color='steelblue', edgecolor='black', alpha=0.7)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.1f}%',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.title('Per-Class Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Emotion', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.ylim(0, 105)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Per-class accuracy plot saved to {save_path}")
    plt.close()

def plot_training_curves(results_dir):
    """Plot training and validation curves from TensorBoard logs"""
    # This would require reading TensorBoard event files
    # For simplicity, we'll skip this or implement later
    pass

def evaluate_model(model_path, data_dir, device):
    """Evaluate trained model"""
    print("\n" + "=" * 60)
    print("Model Evaluation")
    print("=" * 60)
    
    # Load data
    print("\nLoading test dataset...")
    _, _, test_dataset = load_data(data_dir)
    _, _, test_loader = create_dataloaders(
        test_dataset, test_dataset, test_dataset,
        batch_size=32,
        num_workers=4
    )
    
    # Load model
    print(f"Loading model from {model_path}...")
    model = EmotionCNN(num_classes=8)
    checkpoint = torch.load(model_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    # Evaluate
    print("\nRunning inference on test set...")
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for features, labels in test_loader:
            features = features.to(device)
            outputs = model(features)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = (all_preds == all_labels).mean() * 100
    
    print("\n" + "=" * 60)
    print(f"Overall Accuracy: {accuracy:.2f}%")
    print("=" * 60)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=EMOTIONS, digits=3))
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None
    )
    
    print("\nDetailed Per-Class Metrics:")
    print(f"{'Emotion':<12} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
    print("-" * 60)
    for i, emotion in enumerate(EMOTIONS):
        print(f"{emotion:<12} {precision[i]:<10.3f} {recall[i]:<10.3f} {f1[i]:<10.3f} {support[i]:<10.0f}")
    
    # Create visualizations
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    
    plot_confusion_matrix(all_labels, all_preds, results_dir / 'confusion_matrix.png')
    plot_per_class_accuracy(all_labels, all_preds, results_dir / 'per_class_accuracy.png')
    
    # Save detailed results
    results = {
        'overall_accuracy': float(accuracy),
        'per_class_metrics': {
            emotion: {
                'precision': float(precision[i]),
                'recall': float(recall[i]),
                'f1_score': float(f1[i]),
                'support': int(support[i])
            }
            for i, emotion in enumerate(EMOTIONS)
        },
        'confusion_matrix': confusion_matrix(all_labels, all_preds).tolist()
    }
    
    results_path = results_dir / 'evaluation_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Evaluation results saved to {results_path}")
    print("=" * 60)
    
    return results

def main():
    """Main evaluation function"""
    model_path = Path('results/best_model.pth')
    data_dir = Path('data/processed')
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first using: python models/train.py")
        return
    
    if not data_dir.exists():
        print(f"Error: Processed data not found at {data_dir}")
        print("Please prepare the data first using: python data/prepare_data.py")
        return
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    evaluate_model(model_path, data_dir, device)

if __name__ == "__main__":
    main()

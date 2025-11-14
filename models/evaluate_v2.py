"""
Enhanced Model Evaluation and Visualization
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

from models.emotion_cnn_v2 import ImprovedEmotionCNN
from data.dataset import load_data, create_dataloaders
import pandas as pd

EMOTIONS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

def plot_confusion_matrix(y_true, y_pred, save_path):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=EMOTIONS,
        yticklabels=EMOTIONS,
        cbar_kws={'label': 'Count'},
        square=True
    )
    plt.title('Confusion Matrix - Enhanced Speech Emotion Recognition', 
              fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Emotion', fontsize=13)
    plt.xlabel('Predicted Emotion', fontsize=13)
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
    
    # Color bars based on performance
    colors = ['#2ecc71' if acc >= 70 else '#f39c12' if acc >= 50 else '#e74c3c' 
              for acc in accuracies]
    
    plt.figure(figsize=(14, 7))
    bars = plt.bar(EMOTIONS, accuracies, color=colors, edgecolor='black', alpha=0.8, linewidth=1.5)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.1f}%',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.title('Per-Class Accuracy - Enhanced Model', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Emotion', fontsize=13)
    plt.ylabel('Accuracy (%)', fontsize=13)
    plt.ylim(0, 105)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.axhline(y=75, color='red', linestyle='--', linewidth=2, label='Target (75%)')
    plt.legend(fontsize=11)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Per-class accuracy plot saved to {save_path}")
    plt.close()

def plot_comparison(old_results_path, new_results_path, save_path):
    """Plot comparison between old and new model"""
    # Load results
    with open(old_results_path, 'r') as f:
        old_results = json.load(f)
    with open(new_results_path, 'r') as f:
        new_results = json.load(f)
    
    old_preds = np.array(old_results['predictions'])
    old_labels = np.array(old_results['labels'])
    new_preds = np.array(new_results['predictions'])
    new_labels = np.array(new_results['labels'])
    
    # Calculate per-class accuracies
    old_accs = []
    new_accs = []
    
    for class_idx in range(len(EMOTIONS)):
        mask = old_labels == class_idx
        if mask.sum() > 0:
            old_acc = (old_preds[mask] == old_labels[mask]).mean() * 100
            new_acc = (new_preds[mask] == new_labels[mask]).mean() * 100
            old_accs.append(old_acc)
            new_accs.append(new_acc)
        else:
            old_accs.append(0)
            new_accs.append(0)
    
    # Plot comparison
    x = np.arange(len(EMOTIONS))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(14, 7))
    bars1 = ax.bar(x - width/2, old_accs, width, label='Old Model', 
                   color='#e74c3c', alpha=0.8, edgecolor='black')
    bars2 = ax.bar(x + width/2, new_accs, width, label='Enhanced Model', 
                   color='#2ecc71', alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Emotion', fontsize=13)
    ax.set_ylabel('Accuracy (%)', fontsize=13)
    ax.set_title('Model Comparison: Old vs Enhanced', fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(EMOTIONS, rotation=45, ha='right')
    ax.legend(fontsize=12)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_ylim(0, 105)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%',
                   ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Comparison plot saved to {save_path}")
    plt.close()

def evaluate_model(model_path, data_dir, device):
    """Evaluate trained model"""
    print("\n" + "=" * 70)
    print("Enhanced Model Evaluation (V2)")
    print("=" * 70)
    
    # Load metadata to get audio file paths
    metadata_path = Path(data_dir) / 'metadata.csv'
    audio_file_paths = []
    if metadata_path.exists():
        try:
            metadata_df = pd.read_csv(metadata_path)
            print(f"Loaded metadata with {len(metadata_df)} entries")
        except Exception as e:
            print(f"Warning: Could not load metadata: {e}")
            metadata_df = None
    else:
        print("Warning: metadata.csv not found, audio file paths will not be available")
        metadata_df = None
    
    # Load data
    print("\nLoading test dataset...")
    _, _, test_dataset = load_data(data_dir)
    _, _, test_loader = create_dataloaders(
        test_dataset, test_dataset, test_dataset,
        batch_size=32,
        num_workers=4
    )
    
    # Load model
    print(f"Loading enhanced model from {model_path}...")
    model = ImprovedEmotionCNN(num_classes=8, dropout_rate=0.4)
    checkpoint = torch.load(model_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    print(f"Model parameters: {model.get_num_params():,}")
    
    # Evaluate
    print("\nRunning inference on test set...")
    all_preds = []
    all_labels = []
    all_probs = []
    sample_indices = []
    
    with torch.no_grad():
        sample_idx = 0
        for features, labels in test_loader:
            features = features.to(device)
            outputs = model(features)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            batch_size = features.size(0)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            sample_indices.extend(range(sample_idx, sample_idx + batch_size))
            sample_idx += batch_size
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    sample_indices = np.array(sample_indices)
    
    # Calculate metrics
    accuracy = (all_preds == all_labels).mean() * 100
    
    print("\n" + "=" * 70)
    print(f"Overall Accuracy: {accuracy:.2f}%")
    print("=" * 70)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=EMOTIONS, digits=3))
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None
    )
    
    print("\nDetailed Per-Class Metrics:")
    print(f"{'Emotion':<12} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
    print("-" * 70)
    for i, emotion in enumerate(EMOTIONS):
        print(f"{emotion:<12} {precision[i]:<10.3f} {recall[i]:<10.3f} {f1[i]:<10.3f} {support[i]:<10.0f}")
    
    # Create visualizations
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    
    plot_confusion_matrix(all_labels, all_preds, results_dir / 'confusion_matrix_v2.png')
    plot_per_class_accuracy(all_labels, all_preds, results_dir / 'per_class_accuracy_v2.png')
    
    # Plot comparison if old results exist
    old_results_path = results_dir / 'test_results.json'
    new_results_path = results_dir / 'test_results_v2.json'
    if old_results_path.exists() and new_results_path.exists():
        plot_comparison(old_results_path, new_results_path, results_dir / 'model_comparison.png')
    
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
    
    results_path = results_dir / 'evaluation_results_v2.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Evaluation results saved to {results_path}")
    
    # Create detailed JSON with audio files and predictions
    detailed_results = []
    
    # Get test set indices (we need to recreate the split to match indices)
    features_full = np.load(Path(data_dir) / "features.npy")
    labels_full = np.load(Path(data_dir) / "labels.npy")
    
    # Recreate the same split as in load_data
    from sklearn.model_selection import train_test_split
    X_temp, X_test, y_temp, y_test, idx_temp, idx_test = train_test_split(
        features_full, labels_full, np.arange(len(labels_full)),
        test_size=0.15,
        random_state=42,
        stratify=labels_full
    )
    
    # Now idx_test contains the original indices of test samples
    for i, test_idx in enumerate(idx_test):
        result_entry = {
            'sample_id': int(i),
            'original_index': int(test_idx),
            'true_emotion': EMOTIONS[all_labels[i]],
            'true_emotion_id': int(all_labels[i]),
            'predicted_emotion': EMOTIONS[all_preds[i]],
            'predicted_emotion_id': int(all_preds[i]),
            'confidence': float(all_probs[i][all_preds[i]]),
            'all_probabilities': {
                emotion: float(all_probs[i][j]) 
                for j, emotion in enumerate(EMOTIONS)
            },
            'correct': bool(all_preds[i] == all_labels[i])
        }
        
        # Add audio file information if metadata is available
        if metadata_df is not None and test_idx < len(metadata_df):
            metadata_row = metadata_df.iloc[test_idx]
            result_entry['audio_file'] = str(metadata_row.get('modality', '')) + '-' + \
                                        str(metadata_row.get('vocal_channel', '')) + '-' + \
                                        str(metadata_row.get('emotion_code', '')) + '-' + \
                                        str(metadata_row.get('intensity', '')) + '-' + \
                                        str(metadata_row.get('statement', '')) + '-' + \
                                        str(metadata_row.get('repetition', '')) + '-' + \
                                        str(metadata_row.get('actor', '')) + '.wav'
            result_entry['actor'] = str(metadata_row.get('actor', 'unknown'))
            result_entry['intensity'] = str(metadata_row.get('intensity', 'unknown'))
            result_entry['statement'] = str(metadata_row.get('statement', 'unknown'))
            result_entry['repetition'] = str(metadata_row.get('repetition', 'unknown'))
        else:
            result_entry['audio_file'] = f'sample_{test_idx}.wav'
            result_entry['actor'] = 'unknown'
        
        detailed_results.append(result_entry)
    
    # Save detailed results JSON
    detailed_json_path = results_dir / 'detailed_predictions.json'
    with open(detailed_json_path, 'w') as f:
        json.dump({
            'metadata': {
                'model_path': str(model_path),
                'total_samples': len(detailed_results),
                'overall_accuracy': float(accuracy),
                'timestamp': pd.Timestamp.now().isoformat()
            },
            'predictions': detailed_results
        }, f, indent=2)
    
    print(f"✓ Detailed predictions saved to {detailed_json_path}")
    print("=" * 70)
    
    return results

def main():
    """Main evaluation function"""
    model_path = Path('results/best_model_v2.pth')
    data_dir = Path('data/processed')
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train the model first using: python models/train_v2.py")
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

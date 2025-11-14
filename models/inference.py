import torch
import sys
import json
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from models.emotion_cnn_v2 import ImprovedEmotionCNN
from data.prepare_data import extract_features

# Load normalization parameters
with open('data/processed/norm_params.json', 'r') as f:
    norm_params = json.load(f)
    NORM_MEAN = norm_params['mean']
    NORM_STD = norm_params['std']

print(f"Loaded normalization params: mean={NORM_MEAN:.4f}, std={NORM_STD:.4f}")

# Load model
model = ImprovedEmotionCNN(num_classes=8, dropout_rate=0.4)
checkpoint = torch.load('results/best_model_v2.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Extract features from audio
features = extract_features('/home/saad/dev/speaker-emotion-detection/data/ravdess/Actor_02/03-01-08-02-01-01-02.wav')

# IMPORTANT: Normalize features using the same parameters as training
features = (features - NORM_MEAN) / (NORM_STD + 1e-8)

features_tensor = torch.FloatTensor(features).unsqueeze(0).unsqueeze(0)

# Predict
with torch.no_grad():
    output = model(features_tensor)
    probs = torch.softmax(output, dim=1)
    predicted = output.argmax(1)

emotions = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']
print(f"Predicted emotion: {emotions[predicted.item()]}")
print(f"Confidence: {probs[0][predicted].item():.2%}")

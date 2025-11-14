---
title: Speech Emotion Recognition
emoji: 🎭
colorFrom: purple
colorTo: blue
sdk: streamlit
sdk_version: 1.28.0
app_file: app.py
pinned: false
license: mit
---

# Speech Emotion Recognition Demo

This is an interactive demo for detecting emotions from speech audio using a deep CNN model.

## Model

- **Architecture**: Enhanced CNN with Residual Blocks and Channel Attention
- **Parameters**: 11.8M
- **Validation Accuracy**: 75%
- **Test Accuracy**: 66.2%
- **Dataset**: RAVDESS (1,440 samples)

## Features

Upload an audio file and get:
- Primary emotion prediction with confidence
- Top 3 emotion predictions
- Detailed probability distribution
- Interactive visualizations

## Supported Emotions

- 😐 Neutral
- 😌 Calm
- 😊 Happy
- 😢 Sad
- 😠 Angry
- 😨 Fearful
- 🤢 Disgust
- 😲 Surprised

## How to Use

1. Upload a WAV, MP3, OGG, or FLAC audio file
2. Wait for the model to process
3. View the predicted emotion and confidence scores

## Model Repository

Full model details: [yourusername/speech-emotion-recognition](https://huggingface.co/yourusername/speech-emotion-recognition)

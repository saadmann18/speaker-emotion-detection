"""
Streamlit App for Speech Emotion Recognition
Interactive demo for real-time emotion detection
"""

import streamlit as st
import torch
import librosa
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
import sys

# Add parent directory to path
# Running in Hugging Face Spaces - no need to modify path

from emotion_cnn_v2 import ImprovedEmotionCNN
from prepare_data import extract_features

# Configuration
EMOTIONS = ['Neutral', 'Calm', 'Happy', 'Sad', 'Angry', 'Fearful', 'Disgust', 'Surprised']
EMOTION_COLORS = {
    'Neutral': '#95a5a6',
    'Calm': '#3498db',
    'Happy': '#f1c40f',
    'Sad': '#34495e',
    'Angry': '#e74c3c',
    'Fearful': '#9b59b6',
    'Disgust': '#16a085',
    'Surprised': '#e67e22'
}

EMOTION_EMOJIS = {
    'Neutral': '😐',
    'Calm': '😌',
    'Happy': '😊',
    'Sad': '😢',
    'Angry': '😠',
    'Fearful': '😨',
    'Disgust': '🤢',
    'Surprised': '😲'
}

@st.cache_resource
def load_model():
    """Load trained model (cached)"""
    model_path = Path(__file__).parent / 'best_model_v2.pth'
    
    if not model_path.exists():
        st.error(f"Model not found at {model_path}")
        st.info("Please train the model first using: `python models/train_v2.py`")
        return None
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ImprovedEmotionCNN(num_classes=8, dropout_rate=0.4)
    
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    return model, device

def predict_emotion(audio_file, model, device):
    """Predict emotion from audio file"""
    try:
        # Extract features
        features = extract_features(audio_file)
        
        if features is None:
            return None, None
        
        # Convert to tensor
        features_tensor = torch.FloatTensor(features).unsqueeze(0).unsqueeze(0)
        features_tensor = features_tensor.to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(features_tensor)
            probs = torch.softmax(outputs, dim=1)
        
        probs = probs.cpu().numpy()[0]
        predicted_idx = np.argmax(probs)
        
        return predicted_idx, probs
    
    except Exception as e:
        st.error(f"Error processing audio: {e}")
        return None, None

def plot_emotion_bars(probs):
    """Create horizontal bar chart for emotion probabilities"""
    # Sort by probability
    sorted_indices = np.argsort(probs)[::-1]
    sorted_emotions = [EMOTIONS[i] for i in sorted_indices]
    sorted_probs = [probs[i] * 100 for i in sorted_indices]
    sorted_colors = [EMOTION_COLORS[emotion] for emotion in sorted_emotions]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=sorted_emotions,
        x=sorted_probs,
        orientation='h',
        marker=dict(
            color=sorted_colors,
            line=dict(color='rgba(0,0,0,0.3)', width=1)
        ),
        text=[f'{p:.1f}%' for p in sorted_probs],
        textposition='auto',
        hovertemplate='<b>%{y}</b><br>Confidence: %{x:.1f}%<extra></extra>'
    ))
    
    fig.update_layout(
        title='Emotion Prediction Confidence',
        xaxis_title='Confidence (%)',
        yaxis_title='Emotion',
        height=400,
        showlegend=False,
        xaxis=dict(range=[0, 100]),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    
    return fig

def main():
    """Main Streamlit app"""
    # Page config
    st.set_page_config(
        page_title="Speech Emotion Recognition",
        page_icon="🎭",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
        <style>
        .main-header {
            font-size: 3rem;
            font-weight: bold;
            text-align: center;
            color: #2c3e50;
            margin-bottom: 1rem;
        }
        .sub-header {
            font-size: 1.2rem;
            text-align: center;
            color: #7f8c8d;
            margin-bottom: 2rem;
        }
        .emotion-card {
            padding: 2rem;
            border-radius: 10px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            text-align: center;
            margin: 1rem 0;
        }
        .emotion-emoji {
            font-size: 5rem;
        }
        .emotion-name {
            font-size: 2rem;
            font-weight: bold;
            margin: 1rem 0;
        }
        .confidence-score {
            font-size: 1.5rem;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<div class="main-header">🎭 Speech Emotion Recognition</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Detect emotions from speech using deep learning</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.info("""
        This app uses a Convolutional Neural Network (CNN) to classify emotions from speech audio.
        
        **Supported Emotions:**
        - 😐 Neutral
        - 😌 Calm
        - 😊 Happy
        - 😢 Sad
        - 😠 Angry
        - 😨 Fearful
        - 🤢 Disgust
        - 😲 Surprised
        
        **How to use:**
        1. Upload an audio file (WAV or MP3)
        2. Wait for processing
        3. View the predicted emotion and confidence scores
        """)
        
        st.header("🔧 Model Info")
        st.markdown("""
        - **Architecture:** Enhanced CNN with ResNet + Attention
        - **Parameters:** 11.8M
        - **Accuracy:** 75% (validation), 66.2% (test)
        - **Dataset:** RAVDESS (1,440 samples)
        - **Features:** 196-dim (Mel-spec, MFCCs, Chroma, etc.)
        - **Framework:** PyTorch 2.0+
        """)
    
    # Load model
    model_data = load_model()
    
    if model_data is None:
        st.stop()
    
    model, device = model_data
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("📤 Upload Audio")
        uploaded_file = st.file_uploader(
            "Choose an audio file",
            type=['wav', 'mp3', 'ogg', 'flac'],
            help="Upload a speech audio file to detect emotion"
        )
        
        if uploaded_file is not None:
            # Display audio player
            st.audio(uploaded_file, format='audio/wav')
            
            # File info
            st.caption(f"**Filename:** {uploaded_file.name}")
            st.caption(f"**Size:** {uploaded_file.size / 1024:.2f} KB")
    
    with col2:
        st.header("🎯 Prediction Results")
        
        if uploaded_file is not None:
            with st.spinner("🔄 Analyzing audio..."):
                # Predict
                predicted_idx, probs = predict_emotion(uploaded_file, model, device)
                
                if predicted_idx is not None:
                    predicted_emotion = EMOTIONS[predicted_idx]
                    confidence = probs[predicted_idx] * 100
                    
                    # Display main prediction
                    st.markdown(f"""
                        <div class="emotion-card">
                            <div class="emotion-emoji">{EMOTION_EMOJIS[predicted_emotion]}</div>
                            <div class="emotion-name">{predicted_emotion}</div>
                            <div class="confidence-score">Confidence: {confidence:.1f}%</div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Top 3 predictions
                    st.subheader("📊 Top 3 Predictions")
                    top_3_indices = np.argsort(probs)[::-1][:3]
                    
                    for i, idx in enumerate(top_3_indices):
                        emotion = EMOTIONS[idx]
                        prob = probs[idx] * 100
                        
                        col_emoji, col_name, col_bar = st.columns([0.5, 1, 3])
                        
                        with col_emoji:
                            st.markdown(f"<div style='font-size: 2rem;'>{EMOTION_EMOJIS[emotion]}</div>", unsafe_allow_html=True)
                        
                        with col_name:
                            st.markdown(f"**{emotion}**")
                        
                        with col_bar:
                            st.progress(prob / 100)
                            st.caption(f"{prob:.1f}%")
        else:
            st.info("👆 Upload an audio file to get started")
    
    # Detailed visualization
    if uploaded_file is not None and predicted_idx is not None:
        st.markdown("---")
        st.header("📈 Detailed Analysis")
        
        # Plot emotion bars
        fig = plot_emotion_bars(probs)
        st.plotly_chart(fig, use_container_width=True)
        
        # Probability table
        with st.expander("📋 View All Probabilities"):
            prob_df = {
                'Emotion': [f"{EMOTION_EMOJIS[e]} {e}" for e in EMOTIONS],
                'Confidence (%)': [f"{p*100:.2f}" for p in probs]
            }
            st.table(prob_df)
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; color: #7f8c8d;'>
            <p>Built with ❤️ using PyTorch and Streamlit</p>
            <p>Model trained on RAVDESS dataset</p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

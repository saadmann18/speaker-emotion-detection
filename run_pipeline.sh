#!/bin/bash

# Speech Emotion Recognition - Complete Pipeline
# This script runs the entire workflow from data download to model evaluation

echo "=========================================="
echo "Speech Emotion Recognition Pipeline"
echo "=========================================="
echo ""

# Check if voice_ai environment is active
if [[ "$CONDA_DEFAULT_ENV" != "voice_ai" ]]; then
    echo "⚠ Warning: voice_ai conda environment not active"
    echo "Please run: conda activate voice_ai"
    exit 1
fi

# Step 1: Download dataset
echo "Step 1: Downloading RAVDESS dataset..."
echo "=========================================="
python data/download_dataset.py
if [ $? -ne 0 ]; then
    echo "✗ Dataset download failed"
    exit 1
fi
echo ""

# Step 2: Prepare data
echo "Step 2: Extracting features..."
echo "=========================================="
python data/prepare_data.py
if [ $? -ne 0 ]; then
    echo "✗ Feature extraction failed"
    exit 1
fi
echo ""

# Step 3: Train model
echo "Step 3: Training model..."
echo "=========================================="
python models/train.py
if [ $? -ne 0 ]; then
    echo "✗ Training failed"
    exit 1
fi
echo ""

# Step 4: Evaluate model
echo "Step 4: Evaluating model..."
echo "=========================================="
python models/evaluate.py
if [ $? -ne 0 ]; then
    echo "✗ Evaluation failed"
    exit 1
fi
echo ""

# Summary
echo "=========================================="
echo "✓ Pipeline Complete!"
echo "=========================================="
echo ""
echo "Results saved to: results/"
echo "TensorBoard logs: runs/"
echo ""
echo "Next steps:"
echo "  - View results: ls -lh results/"
echo "  - Run demo: streamlit run deployment/app.py"
echo "  - View TensorBoard: tensorboard --logdir=runs/"
echo ""

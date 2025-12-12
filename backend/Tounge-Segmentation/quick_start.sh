#!/bin/bash

# Tongue Segmentation Quick Start Script
# This script sets up the environment and runs the complete pipeline

echo "=============================================="
echo "Tongue Segmentation - Quick Start"
echo "=============================================="
echo ""

# Step 1: Install requirements
echo "[1/4] Installing requirements..."
pip install -q -r requirements.txt
if [ $? -eq 0 ]; then
    echo "✓ Requirements installed"
else
    echo "✗ Failed to install requirements"
    exit 1
fi
echo ""

# Step 2: Prepare dataset
echo "[2/4] Preparing dataset (extracting images from JSON, converting to YOLO format)..."
python prepare_dataset.py
if [ $? -eq 0 ]; then
    echo "✓ Dataset prepared"
else
    echo "✗ Failed to prepare dataset"
    exit 1
fi
echo ""

# Step 3: Train model
echo "[3/4] Training YOLOv8 segmentation model..."
echo "This will take some time depending on your hardware..."
python train.py \
    --data yolo_dataset/tongue_data.yaml \
    --model n \
    --epochs 50 \
    --batch 16 \
    --imgsz 640
    
if [ $? -eq 0 ]; then
    echo "✓ Training complete"
else
    echo "✗ Training failed"
    exit 1
fi
echo ""

# Step 4: Show results
echo "[4/4] Training Results:"
echo "=============================================="
echo "Model weights saved in: runs/segment/tongue_seg_*/"
echo ""
echo "To run inference:"
echo "  yolo segment predict model=runs/segment/tongue_seg_*/weights/best.pt source=path/to/image.jpg"
echo ""
echo "To validate:"
echo "  python train.py --data yolo_dataset/tongue_data.yaml --validate"
echo ""
echo "To export (ONNX):"
echo "  python train.py --export onnx"
echo "=============================================="


# Diabetes Detection using Deep Learning

This project implements a state-of-the-art diabetes detection system using transfer learning with pre-trained deep learning models (MobileNetV2, Xception) and enhanced classifier architectures.

## Features

- **Transfer Learning**: Leverages pre-trained models (MobileNetV2, Xception, MobileNetV3) from the TIMM library
- **Enhanced Architecture**: 
  - Attention mechanisms (Squeeze-and-Excitation, Multi-head Attention)
  - Residual connections in classifier
  - Adaptive classifier design
- **Data Augmentation**: Random rotation, flipping, shifting, and scaling for robust training
- **Post-Training Quantization**: Supports FP16, INT8, and ONNX export for deployment
- **Comprehensive Evaluation**: F1 score, ROC-AUC, confusion matrix, and classification reports

## Dataset Structure

The dataset should be organized in the following structure:

```
Diabetes-detection/
├── train/
│   ├── diabetes/       # Training diabetic images
│   └── nondiabetes/    # Training non-diabetic images
├── valid/
│   ├── diabetes/       # Validation diabetic images
│   └── nondiabetes/    # Validation non-diabetic images
└── test/
    ├── diabetes/       # Test diabetic images
    └── nondiabetes/    # Test non-diabetic images
```

The dataset already has pre-split train/valid/test folders.

## Installation

### Quick Setup

```bash
# Install dependencies
pip install -r requirements.txt
```

### Manual Installation

```bash
pip install torch>=2.0.0 torchvision>=0.15.0
pip install timm>=0.9.0
pip install numpy pillow matplotlib scikit-learn tqdm pandas seaborn
pip install onnx onnxruntime onnxsim  # For quantization
```

## Configuration

All hyperparameters and settings are in `config.py`. Key parameters:

```python
# Model settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 0.001
ARCHITECTURE = 'mobilenetv2_100'  # or 'xception', 'mobilenetv3_large_100'

# Transfer learning
FREEZE_BACKBONE = True
NUM_LAYERS_TO_FINETUNE = 2

# Enhanced features
USE_ATTENTION = True
USE_RESIDUAL = True
USE_ENHANCED_CLASSIFIER = True

# Training
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_METRIC = 'f1'  # 'loss', 'accuracy', or 'f1'
```

## Usage

### 1. Verify Setup

Test that everything is installed correctly:

```bash
python test_setup.py
```

### 2. Training

Train the model from scratch:

```bash
python train.py
```

With custom parameters:

```bash
python train.py --epochs 30 --batch_size 16 --lr 0.0001
```

Resume training from checkpoint:

```bash
python train.py --resume outputs/models/checkpoint_epoch_10.pth
```

### 3. Inference

#### Single Image Prediction

```bash
python inference.py --model outputs/models/best_model.pth \
                    --mode single \
                    --image test/diabetes/r_d_(173).jpg \
                    --visualize
```

#### Batch Prediction

```bash
python inference.py --model outputs/models/best_model.pth \
                    --mode batch \
                    --image_dir test/diabetes/ \
                    --output results.npy
```

#### Evaluate on Test Set

```bash
python inference.py --model outputs/models/best_model.pth \
                    --mode evaluate
```

### 4. Using Quantized Models

#### FP16 Model

```bash
python inference.py --model outputs/quantized_models/model_fp16.pth \
                    --mode single \
                    --image test/diabetes/r_d_(173).jpg \
                    --quantized fp16
```

#### ONNX Model

```bash
python inference.py --model outputs/quantized_models/model_fp32.onnx \
                    --mode single \
                    --image test/diabetes/r_d_(173).jpg \
                    --quantized onnx
```

## Model Architecture

The system uses a transfer learning approach:

1. **Backbone**: Pre-trained MobileNetV2/Xception (ImageNet weights)
   - Frozen for efficient training
   - Last 2 blocks fine-tuned for domain adaptation

2. **Enhanced Classifier**:
   - Residual blocks with batch normalization
   - Squeeze-and-Excitation attention
   - Adaptive dropout
   - Multi-head self-attention (optional)

3. **Output**: Binary classification (Diabetic vs Non-Diabetic)

## Training Process

1. **Data Loading**: Pre-split train/valid/test sets
2. **Augmentation**: Random transformations on training data
3. **Training**: 
   - Adam optimizer
   - Cross-entropy loss
   - Learning rate scheduling (ReduceLROnPlateau)
   - Early stopping based on F1/accuracy/loss
4. **Evaluation**: F1 score, accuracy, ROC-AUC on validation set
5. **Quantization**: Optional post-training quantization

## Output Structure

After training, the following structure is created:

```
outputs/
├── models/
│   ├── best_model.pth              # Best model (based on F1/accuracy)
│   ├── final_model.pth             # Final epoch model
│   └── checkpoint_epoch_*.pth      # Periodic checkpoints
├── quantized_models/               # Quantized versions (if enabled)
│   ├── model_fp32.onnx
│   ├── model_fp16.pth
│   ├── model_int8_dynamic.pth
│   └── model_int8_static.pth
├── evaluation/                     # Test set evaluation
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── test_metrics.npy
├── training_history.png            # Training curves
└── training_history.npy            # Training metrics
```

## Performance Metrics

The system evaluates using:

- **Accuracy**: Overall classification accuracy
- **F1 Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the receiver operating characteristic curve
- **Confusion Matrix**: Visual representation of predictions
- **Per-class Metrics**: Precision, recall, F1 for each class

## Dataset Statistics

Current dataset split:
- **Training**: 2,100 images (1,050 diabetic, 1,050 non-diabetic)
- **Validation**: 600 images (300 diabetic, 300 non-diabetic)
- **Test**: 50 images (25 diabetic, 25 non-diabetic)

## Advanced Features

### Post-Training Quantization

Enable in `config.py`:

```python
ENABLE_QUANTIZATION = True
QUANTIZATION_MODES = ['fp32', 'fp16', 'int8']
EXPORT_ONNX = True
```

Benefits:
- **FP16**: ~50% size reduction, minimal accuracy loss
- **INT8**: ~75% size reduction, faster inference on CPU
- **ONNX**: Cross-platform deployment

### Custom Architecture

To use a different backbone:

```python
# In config.py
ARCHITECTURE = 'xception'  # or 'mobilenetv3_large_100', 'mobilenet', etc.
```

### Fine-tuning Strategy

Adjust the number of layers to fine-tune:

```python
FREEZE_BACKBONE = True
NUM_LAYERS_TO_FINETUNE = 2  # Increase for more aggressive fine-tuning
```

## Troubleshooting

### CUDA Out of Memory

Reduce batch size:
```python
BATCH_SIZE = 16  # or 8
```

### Overfitting

Increase data augmentation or early stopping patience:
```python
USE_AUGMENTATION = True
EARLY_STOPPING_PATIENCE = 15
```

### Poor Performance

Try:
1. Increase number of epochs
2. Adjust learning rate
3. Fine-tune more layers
4. Use a different architecture

## Citation

If you use this code in your research, please cite:

```bibtex
@software{diabetes_detection_2024,
  title={Diabetes Detection using Transfer Learning},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/diabetes-detection}
}
```

## License

MIT License - see LICENSE file for details

## Acknowledgments

- TIMM library for pre-trained models
- PyTorch team for the deep learning framework
- Dataset contributors

## Contact

For questions or issues, please open an issue on GitHub or contact [your-email@example.com]

---

**Note**: This is a research/educational project. Always consult with healthcare professionals for actual medical diagnoses.


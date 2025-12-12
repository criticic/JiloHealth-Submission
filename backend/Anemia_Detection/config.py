"""
Configuration file for Anemia Detection CNN Model
"""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "CP-AnemiC dataset")
ANEMIC_DIR = os.path.join(DATA_DIR, "Anemic")
NON_ANEMIC_DIR = os.path.join(DATA_DIR, "Non-anemic")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")

# Create directories if they don't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Model hyperparameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_EPOCHS = 50
LEARNING_RATE = 0.001
NUM_CLASSES = 2
EARLY_STOPPING_PATIENCE = 10

# Data split
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# Random seed for reproducibility
RANDOM_SEED = 42

# Device
DEVICE = "cuda"  # Will be auto-detected in training script

# Model architecture
USE_XCEPTION = True  # Set to False to use legacy CNN
ARCHITECTURE = 'xception'  # Options: mobilenet, mobilenetv2_100, mobilenetv3_large_100, xception
FREEZE_BACKBONE = True  # Freeze pretrained layers for transfer learning
NUM_LAYERS_TO_FINETUNE = 2  # Number of final blocks/layers to unfreeze

# Enhanced architecture features (keep these for better performance)
USE_ATTENTION = True  # Use attention mechanisms (SE blocks, multi-head attention)
USE_RESIDUAL = True  # Use residual connections in classifier
USE_ENHANCED_CLASSIFIER = True  # Use enhanced classifier head vs simple

CNN_CONFIG = {
    "conv_channels": [32, 64, 128, 256],
    "fc_layers": [512, 256],
    "dropout": 0.5
}

# Data augmentation (as per paper)
USE_AUGMENTATION = True
AUGMENTATION_CONFIG = {
    "rotation_range": 15,           # Random rotation ±15 degrees
    "horizontal_flip": True,        # Random horizontal flip
    "width_shift_range": 0.1,       # Random horizontal shift (10%)
    "height_shift_range": 0.1,      # Random vertical shift (10%)
    "scale_range": (0.9, 1.1)      # Random scaling (0.9x to 1.1x)
}

# Training settings
SAVE_BEST_ONLY = True
CHECKPOINT_FREQUENCY = 5  # Save checkpoint every N epochs
EARLY_STOPPING_METRIC = 'f1'  # Options: 'loss', 'accuracy', 'f1'
USE_5_FOLD_CV = False  # Enable 5-fold cross-validation

# Post-Training Quantization (PTQ) Settings
ENABLE_QUANTIZATION = True  # Enable PTQ after training
QUANTIZATION_MODES = ['fp32', 'fp16', 'int8']  # Models to generate
EXPORT_ONNX = True  # Export to ONNX format
ONNX_OPSET_VERSION = 13  # ONNX opset version

# Quantization calibration
CALIBRATION_BATCHES = 100  # Number of batches for INT8 calibration
INT8_CALIBRATION_METHOD = 'max'  # Options: 'max', 'entropy', 'percentile'


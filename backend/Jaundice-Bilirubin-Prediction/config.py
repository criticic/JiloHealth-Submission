"""
Configuration for the 1DCNN jaundice detection project.
Adjust paths and thresholds to match your local dataset setup.
"""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
LABELS_CSV = DATA_DIR / "labels.csv"  # expects columns: image_path, tsb
MODEL_DIR = PROJECT_ROOT / "artifacts"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
BEST_MODEL_PATH = MODEL_DIR / "best_1dcnn.pt"

# Preprocessing parameters
ROI = {
    "x": 100,  # top-left x of skin ROI (pixels)
    "y": 100,  # top-left y of skin ROI (pixels)
    "w": 300,  # width of ROI
    "h": 300,  # height of ROI
}

# HSV thresholds for yellow card detection
YELLOW_LOWER = (15, 60, 120)
YELLOW_UPPER = (40, 255, 255)

# Target LAB values used for color balancing (tuned for typical yellow card)
TARGET_LAB = (80.0, 0.0, 0.0)

# Model / training hyperparameters
BATCH_SIZE = 32
EPOCHS = 150
LEARNING_RATE = 0.0005  # Lower initial LR with batch norm
EARLY_STOPPING_PATIENCE = 20  # More patience with better regularization
LR_REDUCE_PATIENCE = 8
LR_REDUCE_FACTOR = 0.5
MIN_LR = 1e-6  # Minimum learning rate

FILTERS = [32, 64, 128, 128]
KERNEL_SIZE = 3
POOL_SIZE = 2

DENSE_UNITS = [256, 128]
DROPOUT_RATES = [0.2, 0.3]  # Lower dropout rates with batch normalization

TRAIN_VAL_TEST_SPLIT = (0.7, 0.1, 0.2)
BILIRUBIN_BINS = [0, 5, 10, 1e6]  # mg/dL ranges used for stratification

# Random seed for reproducibility
SEED = 42

# Hardware / backend preference (torch)
PREFER_MPS = True  # use Apple GPU (MPS) if available, else CUDA, else CPU


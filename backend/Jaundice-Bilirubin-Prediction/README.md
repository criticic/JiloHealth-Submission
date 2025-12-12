# 1DCNN Jaundice Detection

Replicates the paper’s dual-branch 1DCNN for neonatal jaundice estimation using RGB and HSV color spaces with a full preprocessing pipeline (yellow card detection, color balancing, skin ROI).

## Setup

```bash
cd /Users/criticic/Projects/COPS/2025/jilo/1dcnn-jaundice
uv venv
source .venv/bin/activate  # or use `uv run` for commands
uv add torch opencv-python numpy scikit-learn matplotlib pandas scipy
```

## Data

- Place images under `data/images/`
- Create `data/labels.csv` with columns: `image_path, tsb`
  - `image_path` can be relative or absolute to each image file

Adjust ROI and thresholds in `config.py` to match your capture setup.

## Train

```bash
uv run python train.py
```

## Evaluate (loads best checkpoint)

```bash
uv run python evaluate.py
```

## Inference

Edit `sample_images` in `inference.py` or call `predict([...])` programmatically:

```bash
uv run python -c "from inference import predict; print(predict(['data/images/sample.jpg']))"
```

## Files

- `preprocessing.py`: yellow card detection, color balance, ROI, channel flattening
- `model.py`: dual 1DCNN branches (RGB+HSV), concatenation, dense head
- `data_loader.py`: CSV loading, preprocessing, stratified splits
- `train.py`: training loop, callbacks, checkpointing
- `evaluate.py`: metrics + plots
- `inference.py`: single/batch prediction helper
- `config.py`: hyperparameters and paths

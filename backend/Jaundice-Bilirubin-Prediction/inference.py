"""
Inference helper for predicting bilirubin levels on new images (PyTorch).
"""

from pathlib import Path
from typing import List

import numpy as np
import torch

import config
from preprocessing import preprocess_batch
from model import build_model
from utils import get_device


def load_model(model_path: Path, sequence_length: int, device: torch.device) -> torch.nn.Module:
    model = build_model(sequence_length=sequence_length).to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def predict(images: List[str], model_path: Path = config.BEST_MODEL_PATH) -> np.ndarray:
    device = get_device(config.PREFER_MPS)
    X_rgb, X_hsv = preprocess_batch(np.array(images))
    seq_len = X_rgb.shape[1]

    rgb_t = torch.from_numpy(X_rgb).permute(0, 2, 1).float().to(device)
    hsv_t = torch.from_numpy(X_hsv).permute(0, 2, 1).float().to(device)

    model = load_model(model_path, sequence_length=seq_len, device=device)
    with torch.no_grad():
        preds = model(rgb_t, hsv_t).cpu().numpy()
    return preds.reshape(-1)


if __name__ == "__main__":
    sample_images = []  # fill with paths
    if not sample_images:
        print("Provide image paths in sample_images to run inference.")
    else:
        outputs = predict(sample_images)
        for path, pred in zip(sample_images, outputs):
            print(f"{path}: predicted TSB={pred:.3f} mg/dL")


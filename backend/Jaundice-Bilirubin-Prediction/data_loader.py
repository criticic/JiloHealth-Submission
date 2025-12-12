"""
Dataset loading and preprocessing utilities.
Expected labels.csv format: image_path, tsb
"""

from pathlib import Path
from typing import Tuple, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import config
import preprocessing
from utils import set_global_determinism, train_val_test_split


def load_labels(csv_path: Path = config.LABELS_CSV) -> pd.DataFrame:
    """Load metadata CSV with columns: image_path, tsb."""
    df = pd.read_csv(csv_path)
    if "image_path" not in df.columns or "tsb" not in df.columns:
        raise ValueError("labels.csv must contain columns: image_path, tsb")
    df["image_path"] = df["image_path"].apply(lambda p: str(Path(p)))
    return df


def preprocess_dataset(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Preprocess all images into RGB and HSV sequences plus labels.
    Returns:
        X_rgb: (N, L, 3)
        X_hsv: (N, L, 3)
        y: (N,)
    """
    rgb_list = []
    hsv_list = []
    labels = []
    for _, row in df.iterrows():
        rgb_seq, hsv_seq = preprocessing.preprocess_image(row["image_path"])
        rgb_list.append(rgb_seq)
        hsv_list.append(hsv_seq)
        labels.append(row["tsb"])

    X_rgb = np.stack(rgb_list, axis=0)
    X_hsv = np.stack(hsv_list, axis=0)
    y = np.array(labels, dtype=np.float32)
    return X_rgb, X_hsv, y


class JaundiceDataset(Dataset):
    def __init__(self, X_rgb: np.ndarray, X_hsv: np.ndarray, y: np.ndarray):
        # convert to channel-first tensors
        self.rgb = torch.from_numpy(X_rgb).permute(0, 2, 1).float()
        self.hsv = torch.from_numpy(X_hsv).permute(0, 2, 1).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self) -> int:
        return self.y.shape[0]

    def __getitem__(self, idx: int):
        return self.rgb[idx], self.hsv[idx], self.y[idx]


def load_data(
    csv_path: Path = config.LABELS_CSV,
) -> Tuple[
    Tuple[np.ndarray, np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Load dataset, preprocess, and produce stratified train/val/test splits."""
    set_global_determinism(config.SEED)
    df = load_labels(csv_path)
    X_rgb, X_hsv, y = preprocess_dataset(df)

    splits = train_val_test_split(
        X_rgb=X_rgb,
        X_hsv=X_hsv,
        y=y,
        splits=config.TRAIN_VAL_TEST_SPLIT,
        bins=tuple(config.BILIRUBIN_BINS),
        seed=config.SEED,
    )
    return splits


"""
Utility functions for metrics, plotting, and reproducibility helpers.
"""

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import random
from torch.utils.data import DataLoader


def set_global_determinism(seed: int) -> None:
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_mps: bool = True) -> torch.device:
    """Return best available torch device."""
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and R² metrics."""
    y_true = y_true.reshape(-1)
    y_pred = y_pred.reshape(-1)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0
    return {"mae": mae, "rmse": rmse, "r2": r2}


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str = "Predicted vs Actual",
) -> None:
    """Scatter plot of predicted vs actual values."""
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.5)
    lims = [
        min(np.min(y_true), np.min(y_pred)),
        max(np.max(y_true), np.max(y_pred)),
    ]
    plt.plot(lims, lims, "r--")
    plt.xlim(lims)
    plt.ylim(lims)
    plt.xlabel("Actual TSB (mg/dL)")
    plt.ylabel("Predicted TSB (mg/dL)")
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str = "Residuals",
) -> None:
    """Residual plot."""
    residuals = y_pred - y_true
    plt.figure(figsize=(6, 4))
    plt.scatter(y_true, residuals, alpha=0.5)
    plt.axhline(0, color="r", linestyle="--")
    plt.xlabel("Actual TSB (mg/dL)")
    plt.ylabel("Residual (Pred - True)")
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def plot_error_hist(
    y_true: np.ndarray, y_pred: np.ndarray, output_path: Path, bins: int = 30
) -> None:
    """Plot histogram of absolute errors."""
    errors = np.abs(y_true - y_pred)
    plt.figure(figsize=(6, 4))
    plt.hist(errors, bins=bins, alpha=0.7)
    plt.xlabel("Absolute Error (mg/dL)")
    plt.ylabel("Frequency")
    plt.title("Error Distribution")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()


def train_val_test_split(
    X_rgb: np.ndarray,
    X_hsv: np.ndarray,
    y: np.ndarray,
    splits: Tuple[float, float, float],
    bins: Tuple[float, float, float],
    seed: int,
) -> Tuple:
    """
    Stratified split based on bilirubin bins.
    bins: iterable of bin edges (e.g., [0,5,10,1e6])
    """
    from sklearn.model_selection import train_test_split

    y_bins = np.digitize(y, bins=bins, right=False)
    train_ratio, val_ratio, test_ratio = splits

    X_rgb_train, X_rgb_temp, X_hsv_train, X_hsv_temp, y_train, y_temp = train_test_split(
        X_rgb, X_hsv, y, test_size=(1 - train_ratio), random_state=seed, stratify=y_bins
    )

    val_fraction = val_ratio / (val_ratio + test_ratio)
    y_temp_bins = np.digitize(y_temp, bins=bins, right=False)

    X_rgb_val, X_rgb_test, X_hsv_val, X_hsv_test, y_val, y_test = train_test_split(
        X_rgb_temp,
        X_hsv_temp,
        y_temp,
        test_size=(1 - val_fraction),
        random_state=seed,
        stratify=y_temp_bins,
    )

    return (
        (X_rgb_train, X_hsv_train, y_train),
        (X_rgb_val, X_hsv_val, y_val),
        (X_rgb_test, X_hsv_test, y_test),
    )


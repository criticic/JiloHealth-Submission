"""
Evaluation utilities for the trained PyTorch 1DCNN model.
"""

from pathlib import Path

import torch

import config
import data_loader
from model import build_model
from utils import (
    get_device,
    plot_error_hist,
    plot_predictions,
    plot_residuals,
    regression_metrics,
)


def evaluate(model_path: Path = config.BEST_MODEL_PATH) -> dict:
    device = get_device(config.PREFER_MPS)
    print(f"Using device: {device}")

    (_, _, _), (_, _, _), (X_rgb_test, X_hsv_test, y_test) = data_loader.load_data()
    dataset = data_loader.JaundiceDataset(X_rgb_test, X_hsv_test, y_test)
    loader = torch.utils.data.DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    sequence_length = X_rgb_test.shape[1]
    model = build_model(sequence_length=sequence_length).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    preds = []
    trues = []
    with torch.no_grad():
        for rgb, hsv, y in loader:
            rgb = rgb.to(device)
            hsv = hsv.to(device)
            out = model(rgb, hsv)
            preds.append(out.cpu())
            trues.append(y)
    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(trues).numpy()

    metrics = regression_metrics(y_true, y_pred)
    print("Test metrics:", metrics)

    plots_dir = config.MODEL_DIR / "plots"
    plot_predictions(y_true, y_pred, plots_dir / "pred_vs_actual.png")
    plot_residuals(y_true, y_pred, plots_dir / "residuals.png")
    plot_error_hist(y_true, y_pred, plots_dir / "error_hist.png")
    return metrics


if __name__ == "__main__":
    evaluate()


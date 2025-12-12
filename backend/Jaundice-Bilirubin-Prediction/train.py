"""
PyTorch training script for the dual-branch 1DCNN model.
"""

from pathlib import Path
from typing import Tuple

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
import pandas as pd

import config
import data_loader
import model as model_builder
from utils import get_device, regression_metrics


def build_dataloaders(
    splits: Tuple,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    (X_rgb_train, X_hsv_train, y_train), (X_rgb_val, X_hsv_val, y_val), (
        X_rgb_test,
        X_hsv_test,
        y_test,
    ) = splits

    train_ds = data_loader.JaundiceDataset(X_rgb_train, X_hsv_train, y_train)
    val_ds = data_loader.JaundiceDataset(X_rgb_val, X_hsv_val, y_val)
    test_ds = data_loader.JaundiceDataset(X_rgb_test, X_hsv_test, y_test)

    train_dl = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)
    test_dl = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False)
    return train_dl, val_dl, test_dl


def evaluate_model(model, dataloader, device):
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for rgb, hsv, y in dataloader:
            rgb = rgb.to(device)
            hsv = hsv.to(device)
            y = y.to(device)
            out = model(rgb, hsv)
            preds.append(out.detach().cpu())
            trues.append(y.detach().cpu())
    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(trues).numpy()
    return regression_metrics(y_true, y_pred)


def train() -> None:
    device = get_device(config.PREFER_MPS)
    print(f"Using device: {device}")

    splits = data_loader.load_data()
    sequence_length = splits[0][0].shape[1]

    train_dl, val_dl, test_dl = build_dataloaders(splits)

    model = model_builder.build_model(sequence_length=sequence_length).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=config.LR_REDUCE_FACTOR, patience=config.LR_REDUCE_PATIENCE,
        min_lr=config.MIN_LR
    )

    best_val = float("inf")
    patience = config.EARLY_STOPPING_PATIENCE
    history = {"loss": [], "val_loss": []}

    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0.0
        for rgb, hsv, y in train_dl:
            rgb = rgb.to(device)
            hsv = hsv.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            out = model(rgb, hsv)
            loss = criterion(out, y)
            loss.backward()
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * y.size(0)

        avg_train = total_loss / len(train_dl.dataset)

        # validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for rgb, hsv, y in val_dl:
                rgb = rgb.to(device)
                hsv = hsv.to(device)
                y = y.to(device)
                out = model(rgb, hsv)
                loss = criterion(out, y)
                val_loss += loss.item() * y.size(0)

        avg_val = val_loss / len(val_dl.dataset)

        scheduler.step(avg_val)

        history["loss"].append(avg_train)
        history["val_loss"].append(avg_val)

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1}/{config.EPOCHS} - loss: {avg_train:.4f} - val_loss: {avg_val:.4f} - lr: {current_lr:.6f}")

        if avg_val < best_val:
            best_val = avg_val
            patience = config.EARLY_STOPPING_PATIENCE
            torch.save(model.state_dict(), config.BEST_MODEL_PATH)
        else:
            patience -= 1
            if patience <= 0:
                print("Early stopping.")
                break

    # Load best weights
    model.load_state_dict(torch.load(config.BEST_MODEL_PATH, map_location=device))

    # Evaluate on test
    metrics = evaluate_model(model, test_dl, device)
    print("Test metrics:", metrics)

    # Save final model
    torch.save(model.state_dict(), config.MODEL_DIR / "final_1dcnn.pt")

    # Persist training history
    history_path = Path(config.MODEL_DIR / "history.csv")
    history_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(history_path, index=False)


if __name__ == "__main__":
    train()


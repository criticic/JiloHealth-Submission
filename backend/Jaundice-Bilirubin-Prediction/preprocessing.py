"""
Preprocessing pipeline: yellow card detection, color balancing, skin ROI extraction,
and conversion of color channels to 1D sequences for the 1DCNN.
"""

from typing import Dict, Tuple

import cv2
import numpy as np

import config


def load_image(path: str) -> np.ndarray:
    """Load an image in BGR format."""
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(f"Could not read image at {path}")
    return image


def _find_yellow_card_mask(hsv_img: np.ndarray) -> np.ndarray:
    lower = np.array(config.YELLOW_LOWER, dtype=np.uint8)
    upper = np.array(config.YELLOW_UPPER, dtype=np.uint8)
    mask = cv2.inRange(hsv_img, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask


def _extract_largest_contour(mask: np.ndarray) -> Tuple[int, int, int, int]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0, 0, mask.shape[1], mask.shape[0]
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    return x, y, w, h


def color_balance_with_card(bgr_img: np.ndarray) -> np.ndarray:
    """
    Use the yellow card as reference to color balance the entire image.
    Falls back to no-op if card not detected.
    """
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    mask = _find_yellow_card_mask(hsv)
    x, y, w, h = _extract_largest_contour(mask)
    card_region = bgr_img[y : y + h, x : x + w]

    if card_region.size == 0 or w * h < 50:
        return bgr_img

    lab_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_card = cv2.cvtColor(card_region, cv2.COLOR_BGR2LAB).astype(np.float32)
    card_mean = cv2.mean(lab_card)[:3]

    target_L, target_a, target_b = config.TARGET_LAB
    for channel, target in zip(range(3), (target_L, target_a, target_b)):
        lab_img[:, :, channel] += target - card_mean[channel]

    lab_img = np.clip(lab_img, 0, 255).astype(np.uint8)
    balanced = cv2.cvtColor(lab_img, cv2.COLOR_LAB2BGR)
    return balanced


def extract_skin_roi(img_bgr: np.ndarray) -> np.ndarray:
    """Extract a fixed ROI assumed to cover skin."""
    x, y, w, h = config.ROI["x"], config.ROI["y"], config.ROI["w"], config.ROI["h"]
    x2 = min(img_bgr.shape[1], x + w)
    y2 = min(img_bgr.shape[0], y + h)
    x = max(0, x)
    y = max(0, y)
    roi = img_bgr[y:y2, x:x2]
    if roi.size == 0:
        raise ValueError("Skin ROI is empty; adjust ROI settings in config.py")
    return roi


def _flatten_normalize(img: np.ndarray) -> np.ndarray:
    """Normalize to [0,1] and flatten to (length, channels)."""
    arr = img.astype(np.float32) / 255.0
    flat = arr.reshape(-1, arr.shape[2])
    return flat


def preprocess_image(
    path: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Full preprocessing pipeline.
    Returns:
        rgb_seq: (length, 3)
        hsv_seq: (length, 3)
    """
    bgr = load_image(path)
    balanced = color_balance_with_card(bgr)
    skin_roi = extract_skin_roi(balanced)

    rgb_roi = cv2.cvtColor(skin_roi, cv2.COLOR_BGR2RGB)
    hsv_roi = cv2.cvtColor(skin_roi, cv2.COLOR_BGR2HSV)

    rgb_seq = _flatten_normalize(rgb_roi)
    hsv_seq = _flatten_normalize(hsv_roi)
    return rgb_seq, hsv_seq


def preprocess_batch(paths: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocess a batch of image paths into RGB and HSV sequences."""
    rgb_list = []
    hsv_list = []
    for p in paths:
        rgb_seq, hsv_seq = preprocess_image(p)
        rgb_list.append(rgb_seq)
        hsv_list.append(hsv_seq)
    return np.stack(rgb_list, axis=0), np.stack(hsv_list, axis=0)


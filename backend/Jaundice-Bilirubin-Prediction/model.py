"""
PyTorch implementation of dual-branch 1DCNN (RGB + HSV) with feature concatenation.
Input expected shape per branch: (batch, channels, length)
"""

from typing import Tuple

import torch
import torch.nn as nn

import config


class ConvBranch(nn.Module):
    def __init__(self, in_channels: int, filters: list[int], kernel_size: int, pool_size: int):
        super().__init__()
        layers = []
        current_channels = in_channels
        for f in filters:
            layers.append(nn.Conv1d(current_channels, f, kernel_size, padding="same"))
            layers.append(nn.BatchNorm1d(f))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool1d(kernel_size=pool_size, stride=pool_size, padding=0))
            current_channels = f
        self.features = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using He initialization for ReLU activations"""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        out = self.features(x)
        return out.flatten(start_dim=1)


class Dual1DCNN(nn.Module):
    def __init__(
        self,
        sequence_length: int,
        rgb_channels: int = 3,
        hsv_channels: int = 3,
    ):
        super().__init__()
        self.rgb_branch = ConvBranch(rgb_channels, config.FILTERS, config.KERNEL_SIZE, config.POOL_SIZE)
        self.hsv_branch = ConvBranch(hsv_channels, config.FILTERS, config.KERNEL_SIZE, config.POOL_SIZE)

        # compute flattened size by passing dummy through
        with torch.no_grad():
            dummy = torch.zeros(1, rgb_channels, sequence_length)
            rgb_dim = self.rgb_branch(dummy).shape[1]
            hsv_dim = self.hsv_branch(dummy).shape[1]
        concat_dim = rgb_dim + hsv_dim

        self.head = nn.Sequential(
            nn.Linear(concat_dim, config.DENSE_UNITS[0]),
            nn.BatchNorm1d(config.DENSE_UNITS[0]),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT_RATES[0]),
            nn.Linear(config.DENSE_UNITS[0], config.DENSE_UNITS[1]),
            nn.BatchNorm1d(config.DENSE_UNITS[1]),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT_RATES[1]),
            nn.Linear(config.DENSE_UNITS[1], 1),
        )
        self._init_weights()

    def _init_weights(self):
        """Initialize weights for the dense head"""
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, rgb: torch.Tensor, hsv: torch.Tensor) -> torch.Tensor:
        rgb_feat = self.rgb_branch(rgb)
        hsv_feat = self.hsv_branch(hsv)
        concat = torch.cat([rgb_feat, hsv_feat], dim=1)
        return self.head(concat).squeeze(1)


def build_model(sequence_length: int) -> nn.Module:
    return Dual1DCNN(sequence_length=sequence_length)


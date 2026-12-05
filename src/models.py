"""Neural network architectures for Brain Tumor MRI classification."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class VGGResidualBlock(nn.Module):
    """Two-conv VGG block with BatchNorm, optional 1x1 residual projection, and MaxPool."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        pad = kernel_size // 2

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=pad)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=pad)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if in_channels != out_channels:
            self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.conv3 = None

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3 is not None:
            X = self.conv3(X)
        Y += X
        return self.pool(F.relu(Y))


def build_vgg5_flat(in_channels: int = 1, num_classes: int = 4) -> nn.Sequential:
    """Custom 5-block VGG-Residual CNN with a 2-layer dense classification head."""
    return nn.Sequential(
        VGGResidualBlock(in_channels, 32, kernel_size=5),
        VGGResidualBlock(32, 64, kernel_size=5),
        VGGResidualBlock(64, 128, kernel_size=3),
        VGGResidualBlock(128, 256, kernel_size=3),
        VGGResidualBlock(256, 256, kernel_size=3),
        nn.Flatten(),
        nn.Dropout(p=0.5),
        nn.Linear(12544, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(128, num_classes),
    )


def build_vgg5_adaptive(in_channels: int = 1, num_classes: int = 4) -> nn.Sequential:
    """Custom 5-block VGG-Residual CNN with an Adaptive Average Pooling head."""
    return nn.Sequential(
        VGGResidualBlock(in_channels, 32, kernel_size=5),
        VGGResidualBlock(32, 64, kernel_size=5),
        VGGResidualBlock(64, 128, kernel_size=3),
        VGGResidualBlock(128, 256, kernel_size=3),
        VGGResidualBlock(256, 256, kernel_size=3),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes),
    )


def build_alexnet(in_channels: int = 1, num_classes: int = 4) -> nn.Sequential:
    """Classical AlexNet architecture adapted for 224x224 inputs."""
    return nn.Sequential(
        nn.Conv2d(in_channels, 96, kernel_size=11, stride=4, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2),
        nn.Conv2d(96, 256, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2),
        nn.Conv2d(256, 384, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(384, 384, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(384, 384, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2),
        nn.Flatten(),
        nn.Linear(9600, 4096),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(4096, 4096),
        nn.ReLU(),
        nn.Dropout(p=0.5),
        nn.Linear(4096, num_classes),
    )


class Inception(nn.Module):
    """Multi-branch Inception block used in GoogLeNet."""

    def __init__(
        self,
        in_channels: int,
        c1: int,
        c2: tuple[int, int],
        c3: tuple[int, int],
        c4: int,
    ) -> None:
        super().__init__()
        self.p1_1 = nn.Conv2d(in_channels, c1, kernel_size=1)
        self.p2_1 = nn.Conv2d(in_channels, c2[0], kernel_size=1)
        self.p2_2 = nn.Conv2d(c2[0], c2[1], kernel_size=3, padding=1)
        self.p3_1 = nn.Conv2d(in_channels, c3[0], kernel_size=1)
        self.p3_2 = nn.Conv2d(c3[0], c3[1], kernel_size=5, padding=2)
        self.p4_1 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.p4_2 = nn.Conv2d(in_channels, c4, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p1 = F.relu(self.p1_1(x))
        p2 = F.relu(self.p2_2(F.relu(self.p2_1(x))))
        p3 = F.relu(self.p3_2(F.relu(self.p3_1(x))))
        p4 = F.relu(self.p4_2(self.p4_1(x)))
        return torch.cat((p1, p2, p3, p4), dim=1)


def build_googlenet(in_channels: int = 1, num_classes: int = 4) -> nn.Sequential:
    """Classical GoogLeNet architecture adapted for arbitrary input channels and classes."""
    return nn.Sequential(
        nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        nn.Conv2d(64, 64, kernel_size=1),
        nn.ReLU(),
        nn.Conv2d(64, 192, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        Inception(192, 64, (96, 128), (16, 32), 32),
        Inception(256, 128, (128, 192), (32, 96), 64),
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        Inception(480, 192, (96, 208), (16, 48), 64),
        Inception(512, 160, (112, 224), (24, 64), 64),
        Inception(512, 128, (128, 256), (24, 64), 64),
        Inception(512, 112, (144, 288), (32, 64), 64),
        Inception(528, 256, (160, 320), (32, 128), 128),
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        Inception(832, 256, (160, 320), (32, 128), 128),
        Inception(832, 384, (192, 384), (48, 128), 128),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(1024, num_classes),
    )


def get_model(name: str, in_channels: int = 1, num_classes: int = 4) -> nn.Module:
    """Instantiate a model by name: vgg5_flat, vgg5_adaptive, alexnet, or googlenet."""
    builders = {
        "vgg5_flat": build_vgg5_flat,
        "vgg5_adaptive": build_vgg5_adaptive,
        "alexnet": build_alexnet,
        "googlenet": build_googlenet,
    }
    if name not in builders:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(builders)}.")
    return builders[name](in_channels=in_channels, num_classes=num_classes)

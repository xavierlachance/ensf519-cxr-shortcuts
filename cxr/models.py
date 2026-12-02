"""The five models of the proposal (Table 2). Every model maps (image, meta) to 14 logits.

- A:        small residual CNN trained from scratch (about 2.5 M parameters), 1 grey input channel
- B:        ImageNet-pretrained DenseNet-121 with a new 14-output layer (CheXNet-style)
- C:        B plus an MLP on age, sex and view, joined to the image features before the last layer
- C_noview: C without the view
- baseline: MLP on age, sex and view only (no image)

`image` is a float tensor [B, 1, H, W] in [0, 1]; `meta` is [B, 3] = (age/100, sex M=1, view AP=1).

The image models also expose their two halves, which the shortcut tests (cxr.shortcuts) need:
- feature_maps(image): the last convolutional maps after ReLU (A: 256 x H/32 x W/32, B/C: 1024 x H/32 x W/32)
- classify(maps, meta): pooling and the last layer(s), so forward(image, meta) = classify(feature_maps(image), meta)
- image_features(image): the pooled maps alone (no patient information), for probes on frozen features
Splitting forward this way adds no layer, so the saved weights (state dict) are unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from cxr.config import IMAGENET_MEAN, IMAGENET_STD, META_FEATURES, NUM_LABELS

MODEL_NAMES = ("A", "B", "C", "C_noview", "baseline")
USES_IMAGES = {"A": True, "B": True, "C": True, "C_noview": True, "baseline": False}
META_COLUMNS = {name: i for i, name in enumerate(META_FEATURES)}


class ResidualBlock(nn.Module):
    """conv3x3-BN-ReLU-conv3x3-BN plus a (projected) skip connection, then ReLU. Halves the resolution."""

    def __init__(self, c_in: int, c_out: int, stride: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.skip(x), inplace=True)


class SmallCNN(nn.Module):
    """Model A: 5 residual blocks (224 -> 7 pixels), global average pooling, dropout, 14 outputs."""

    uses_images = True

    def __init__(self, num_labels: int = NUM_LABELS, channels: tuple[int, ...] = (32, 64, 128, 256, 256), dropout: float = 0.2):
        super().__init__()
        blocks, c_in = [], 1
        for c_out in channels:
            blocks.append(ResidualBlock(c_in, c_out, stride=2))
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(c_in, num_labels)

    def feature_maps(self, image: torch.Tensor) -> torch.Tensor:
        """Output of the last residual block (ends with a ReLU): [B, 256, H/32, W/32]."""
        return self.features((image - 0.5) / 0.25)

    def classify(self, maps: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.dropout(F.adaptive_avg_pool2d(maps, 1).flatten(1)))

    def image_features(self, image: torch.Tensor) -> torch.Tensor:
        """Pooled image features [B, 256], the input of the last layer."""
        return F.adaptive_avg_pool2d(self.feature_maps(image), 1).flatten(1)

    def forward(self, image: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        return self.classify(self.feature_maps(image), meta)


class DenseNetClassifier(nn.Module):
    """Models B, C and C_noview: DenseNet-121 features (1024 values after pooling), optionally joined with
    an MLP embedding (32 values) of the selected patient-information columns, then one linear layer."""

    uses_images = True

    def __init__(
        self,
        num_labels: int = NUM_LABELS,
        pretrained: bool = True,
        meta_columns: tuple[int, ...] = (),
        meta_hidden: int = 32,
    ):
        super().__init__()
        from torchvision.models import DenseNet121_Weights, densenet121

        backbone = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = backbone.features
        n_features = backbone.classifier.in_features  # 1024
        self.meta_columns = list(meta_columns)
        self.meta_mlp = None
        if self.meta_columns:
            self.meta_mlp = nn.Sequential(
                nn.Linear(len(self.meta_columns), meta_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(meta_hidden, meta_hidden),
                nn.ReLU(inplace=True),
            )
            n_features += meta_hidden
        self.head = nn.Linear(n_features, num_labels)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.channels_last = False

    def use_channels_last(self) -> DenseNetClassifier:
        """Store weights and inputs in channels-last order (faster convolutions with mixed precision on GPU)."""
        self.channels_last = True
        return self.to(memory_format=torch.channels_last)

    def feature_maps(self, image: torch.Tensor) -> torch.Tensor:
        """DenseNet features after the final ReLU: [B, 1024, H/32, W/32]."""
        x = (image.expand(-1, 3, -1, -1) - self.mean) / self.std  # grey -> 3 channels, ImageNet normalisation
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        # Not in place: the maps must stay a separate tensor that Grad-CAM can take gradients with respect to.
        return F.relu(self.features(x))

    def classify(self, maps: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        x = F.adaptive_avg_pool2d(maps, 1).flatten(1)
        if self.meta_mlp is not None:
            x = torch.cat([x, self.meta_mlp(meta[:, self.meta_columns])], dim=1)
        return self.head(x)

    def image_features(self, image: torch.Tensor) -> torch.Tensor:
        """Pooled image features [B, 1024], without the patient-information embedding of C."""
        return F.adaptive_avg_pool2d(self.feature_maps(image), 1).flatten(1)

    def forward(self, image: torch.Tensor, meta: torch.Tensor | None = None) -> torch.Tensor:
        return self.classify(self.feature_maps(image), meta)


class MetaMLP(nn.Module):
    """Baseline: what can be guessed from age, sex and view alone."""

    uses_images = False

    def __init__(self, num_labels: int = NUM_LABELS, meta_columns: tuple[int, ...] = (0, 1, 2), hidden: int = 64):
        super().__init__()
        self.meta_columns = list(meta_columns)
        self.net = nn.Sequential(
            nn.Linear(len(self.meta_columns), hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_labels),
        )

    def forward(self, image: torch.Tensor | None, meta: torch.Tensor) -> torch.Tensor:
        return self.net(meta[:, self.meta_columns])


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    age, sex, view = META_COLUMNS["age"], META_COLUMNS["sex"], META_COLUMNS["view"]
    if name == "A":
        return SmallCNN()
    if name == "B":
        return DenseNetClassifier(pretrained=pretrained)
    if name == "C":
        return DenseNetClassifier(pretrained=pretrained, meta_columns=(age, sex, view))
    if name == "C_noview":
        return DenseNetClassifier(pretrained=pretrained, meta_columns=(age, sex))
    if name == "baseline":
        return MetaMLP(meta_columns=(age, sex, view))
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

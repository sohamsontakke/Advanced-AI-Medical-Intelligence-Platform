"""
Model definition for Knee Osteoarthritis KL-Grade classification.

Architecture: EfficientNet-B0 (torchvision) with a replaced classifier head.
This exact class must match the architecture used in training/train_colab.ipynb
so that state_dict keys line up when loading trained weights.
"""
import torch
import torch.nn as nn
from torchvision import models

from app import config


def build_model(num_classes: int = config.NUM_CLASSES, pretrained: bool = False) -> nn.Module:
    """Builds the EfficientNet-B0 backbone with a custom classification head."""
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(256, num_classes),
    )
    return model


_model_cache: nn.Module | None = None


def load_model() -> nn.Module:
    """Loads the trained model weights once and caches the instance."""
    global _model_cache
    if _model_cache is not None:
        return _model_cache

    model = build_model(pretrained=False)
    device = torch.device(config.DEVICE if torch.cuda.is_available() or config.DEVICE == "cpu" else "cpu")

    try:
        state_dict = torch.load(config.MODEL_PATH, map_location=device)
        # Support both raw state_dict and {"model_state_dict": ...} checkpoints
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        model.load_state_dict(state_dict)
        print(f"[model] Loaded trained weights from {config.MODEL_PATH}")
    except FileNotFoundError:
        print(
            f"[model] WARNING: no trained weights found at {config.MODEL_PATH}. "
            "Serving with randomly initialized weights - train the model first "
            "using training/train_colab.ipynb and place the .pth file there."
        )

    model.to(device)
    model.eval()
    _model_cache = model
    return model


def get_target_layer(model: nn.Module):
    """Returns the last convolutional layer used as the Grad-CAM target."""
    return model.features[-1]

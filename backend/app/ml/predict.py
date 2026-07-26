import uuid
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from app import config
from app.ml.gradcam import GradCAM, overlay_heatmap
from app.ml.model import get_target_layer, load_model

_preprocess = transforms.Compose(
    [
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.Grayscale(num_output_channels=3),  # X-rays are single-channel
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def run_inference(image_path: str) -> dict:
    """
    Runs the full pipeline: preprocess -> predict -> Grad-CAM -> save overlay.
    Returns a dict with all fields needed to persist a PredictionRecord and
    build the LLM prompt.
    """
    model = load_model()
    device = next(model.parameters()).device

    pil_img = Image.open(image_path).convert("RGB")
    input_tensor = _preprocess(pil_img).unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)

    target_layer = get_target_layer(model)
    cam = GradCAM(model, target_layer)
    heatmap, pred_idx, probs = cam.generate(input_tensor)
    cam.remove_hooks()

    original_bgr = cv2.cvtColor(np.array(pil_img.resize((config.IMG_SIZE, config.IMG_SIZE))), cv2.COLOR_RGB2BGR)
    overlay = overlay_heatmap(heatmap, original_bgr)

    gradcam_filename = f"gradcam_{uuid.uuid4().hex}.jpg"
    gradcam_path = config.GRADCAM_DIR / gradcam_filename
    cv2.imwrite(str(gradcam_path), overlay)

    confidence_scores = {config.CLASS_NAMES[i]: float(probs[i]) for i in range(config.NUM_CLASSES)}

    return {
        "predicted_class_idx": pred_idx,
        "predicted_class_name": config.CLASS_NAMES[pred_idx],
        "confidence": float(probs[pred_idx]),
        "confidence_scores": confidence_scores,
        "gradcam_path": str(gradcam_path),
        "gradcam_filename": gradcam_filename,
    }

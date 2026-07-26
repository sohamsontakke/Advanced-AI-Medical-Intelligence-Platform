"""
Custom Grad-CAM implementation (no external XAI dependency) so the internals
are fully transparent for the technical evaluation.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks
via Gradient-based Localization", ICCV 2017.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(self, input_tensor: torch.Tensor, class_idx: int | None = None):
        """
        input_tensor: (1, C, H, W), requires no pre-existing grad state.
        Returns: (heatmap [H,W] in 0..1, predicted_class_idx, softmax_probs)
        """
        self.model.zero_grad()
        output = self.model(input_tensor)  # (1, num_classes)
        probs = F.softmax(output, dim=1)[0]

        if class_idx is None:
            class_idx = int(torch.argmax(probs).item())

        score = output[0, class_idx]
        score.backward(retain_graph=False)

        gradients = self.gradients[0]      # (C, h, w)
        activations = self.activations[0]  # (C, h, w)

        weights = gradients.mean(dim=(1, 2))  # Global Average Pooling of gradients -> (C,)
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32, device=activations.device)
        for c, w in enumerate(weights):
            cam += w * activations[c]

        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        heatmap = cam.cpu().numpy()
        return heatmap, class_idx, probs.detach().cpu().numpy()


def overlay_heatmap(heatmap: np.ndarray, original_bgr: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Resizes the CAM heatmap to the original image size and overlays it as a color map."""
    h, w = original_bgr.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(colored, alpha, original_bgr, 1 - alpha, 0)
    return overlay

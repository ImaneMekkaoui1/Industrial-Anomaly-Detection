"""
Architectures PyTorch, chargement autonome des checkpoints et génération Grad-CAM
pour le projet « Classification d'anomalies industrielles ».

Ce module est partagé entre le script d'entraînement (train.py) et l'API FastAPI
(backend/app.py), garantissant que les modèles sauvegardés (.pth) sont rechargeables
sans aucune dépendance au notebook Jupyter.
"""

from __future__ import annotations

import base64
import io
import threading
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models

matplotlib.use("Agg")

_GRADCAM_LOCK = threading.Lock()


class BaselineCNN(nn.Module):
    """
    Modèle de référence (Baseline) : CNN léger entraîné from scratch.
    Sert de point de comparaison avant l'utilisation du Transfer Learning.
    """

    def __init__(self, num_classes: int = 3, dropout: float = 0.35) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.7),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x)
        return self.classifier(x)


def build_resnet18_improved(
    num_classes: int = 3,
    pretrained: bool = True,
    dropout: float = 0.4,
) -> nn.Module:
    """
    Modèle amélioré : ResNet-18 pré-entraîné sur ImageNet avec tête régularisée
    (Dropout + couche cachée intermédiaire) pour le fine-tuning industriel.
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout * 0.75),
        nn.Linear(128, num_classes),
    )
    return model


def build_model(
    arch_name: str,
    num_classes: int = 3,
    pretrained: bool = False,
    dropout: float = 0.4,
) -> nn.Module:
    """Instancie l'architecture PyTorch correspondant au nom sauvegardé dans le checkpoint."""
    normalized = arch_name.lower().strip()
    if normalized in {"baseline_cnn", "baseline"}:
        return BaselineCNN(num_classes=num_classes, dropout=dropout)
    if normalized in {"resnet18_improved", "resnet18"}:
        return build_resnet18_improved(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
        )
    raise ValueError(f"Architecture non reconnue : '{arch_name}'")


def get_gradcam_target_layer(model: nn.Module, arch_name: str) -> nn.Module:
    """Retourne la dernière couche convolutionnelle cible pour l'explicabilité Grad-CAM."""
    normalized = arch_name.lower().strip()
    if normalized in {"resnet18_improved", "resnet18"}:
        return model.layer4[-1]
    if normalized in {"baseline_cnn", "baseline"}:
        return model.block3[2]  # ReLU du dernier bloc convolutif
    raise ValueError(f"Couche cible Grad-CAM non définie pour '{arch_name}'")


def load_checkpoint_model(
    checkpoint_path: Path | str,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """
    Recharge un modèle PyTorch sauvegardé (.pth) sans dépendance au code du notebook.
    Retourne (modèle en mode eval sur device, dictionnaire de métadonnées).
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch_name = checkpoint.get("architecture", "resnet18_improved")
    num_classes = int(checkpoint.get("num_classes", 3))
    dropout = float(checkpoint.get("dropout", 0.4))

    model = build_model(
        arch_name=arch_name,
        num_classes=num_classes,
        pretrained=False,
        dropout=dropout,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    return model, metadata


def compute_gradcam_overlay_base64(
    model: nn.Module,
    arch_name: str,
    input_tensor: torch.Tensor,
    original_image: Image.Image,
    target_class_idx: int,
    alpha: float = 0.42,
) -> str:
    """
    Calcule la carte de saillance Grad-CAM pour `target_class_idx`,
    superpose la heatmap sur l'image originale et encode le résultat en PNG base64.
    """
    target_layer = get_gradcam_target_layer(model, arch_name)

    with _GRADCAM_LOCK:
        activations_holder: dict[str, torch.Tensor] = {}
        gradients_holder: dict[str, torch.Tensor] = {}

        def forward_hook(_module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
            activations_holder["value"] = output

            def grad_hook(grad: torch.Tensor) -> None:
                gradients_holder["value"] = grad

            output.register_hook(grad_hook)

        handle = target_layer.register_forward_hook(forward_hook)
        try:
            model.zero_grad(set_to_none=True)
            tensor_for_grad = input_tensor.clone().detach().requires_grad_(True)
            logits = model(tensor_for_grad)
            score = logits[0, target_class_idx]
            score.backward()

            activations = activations_holder["value"].detach()
            gradients = gradients_holder["value"].detach()
        finally:
            handle.remove()
            model.zero_grad(set_to_none=True)

    # Moyenne globale des gradients sur les dimensions spatiales (H, W)
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations).sum(dim=1, keepdim=True)
    cam = F.relu(cam)

    # Redimensionnement aux dimensions exactes de l'image d'origine
    orig_w, orig_h = original_image.size
    cam_resized = F.interpolate(
        cam,
        size=(orig_h, orig_w),
        mode="bilinear",
        align_corners=False,
    )[0, 0].cpu().numpy()

    cam_min = float(cam_resized.min())
    cam_max = float(cam_resized.max())
    if cam_max - cam_min > 1e-8:
        cam_norm = (cam_resized - cam_min) / (cam_max - cam_min)
    else:
        cam_norm = np.zeros_like(cam_resized, dtype=np.float32)

    colormap = matplotlib.colormaps["turbo"]
    heatmap_rgba = colormap(cam_norm)
    heatmap_rgb = (heatmap_rgba[:, :, :3] * 255.0).astype(np.float32)

    orig_rgb = np.asarray(original_image.convert("RGB"), dtype=np.float32)
    blended = (1.0 - alpha) * orig_rgb + alpha * heatmap_rgb
    blended_uint8 = np.clip(blended, 0, 255).astype(np.uint8)

    overlay_img = Image.fromarray(blended_uint8)
    buf = io.BytesIO()
    overlay_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")

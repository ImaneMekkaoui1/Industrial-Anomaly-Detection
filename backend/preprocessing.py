"""
Module partagé de prétraitement des images pour le projet
« Classification d'anomalies industrielles » (Magnetic Tile Surface Defects).

Ce module garantit l'utilisation rigoureuse du même pipeline de prétraitement
pendant l'entraînement, l'évaluation et l'inférence via l'API FastAPI.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

# Paramètres canoniques de prétraitement (partagés entraînement / API)
INPUT_SIZE: tuple[int, int] = (224, 224)
IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]

# Contraintes de validation des fichiers uploadés
MAX_IMAGE_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 Mo
ALLOWED_CONTENT_TYPES: set[str] = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/bmp",
    "image/webp",
    "image/tiff",
}
ALLOWED_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

DEFAULT_MAPPING_PATH = Path(__file__).resolve().parent.parent / "models" / "class_mapping.json"


class ImageValidationError(ValueError):
    """Exception levée lorsqu'une image uploadée est vide ou corrompue."""


class UnsupportedImageTypeError(TypeError):
    """Exception levée lorsque le type MIME ou l'extension n'est pas une image supportée."""


class ImageTooLargeError(ValueError):
    """Exception levée lorsque la taille du fichier dépasse la limite autorisée."""


def load_class_mapping(mapping_path: Path | str | None = None) -> dict[str, Any]:
    """Charge le mapping des classes depuis models/class_mapping.json."""
    path = Path(mapping_path) if mapping_path else DEFAULT_MAPPING_PATH
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_train_transform(img_size: tuple[int, int] = INPUT_SIZE) -> transforms.Compose:
    """
    Pipeline de prétraitement et d'augmentation pour l'entraînement.

    On utilise un redimensionnement complet sans recadrage central afin de ne pas
    perdre les défauts situés près des bordures (ex. MT_Fray, MT_Break).
    """
    return transforms.Compose(
        [
            transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transform(img_size: tuple[int, int] = INPUT_SIZE) -> transforms.Compose:
    """
    Pipeline déterministe pour la validation, le test et l'inférence API.
    """
    return transforms.Compose(
        [
            transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def validate_upload_metadata(filename: str | None, content_type: str | None) -> None:
    """Vérifie le type MIME et l'extension du fichier envoyé à l'API."""
    ext = Path(filename).suffix.lower() if filename else ""
    ctype = (content_type or "").lower().split(";")[0].strip()

    if ctype and ctype not in ALLOWED_CONTENT_TYPES:
        # Certains clients HTTP envoient application/octet-stream ; on autorise si l'extension est valide
        if not (ctype == "application/octet-stream" and ext in ALLOWED_EXTENSIONS):
            raise UnsupportedImageTypeError(
                f"Type de fichier non supporté ('{ctype}'). Formats acceptés : JPG, PNG, BMP, WEBP, TIFF."
            )
    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedImageTypeError(
            f"Extension de fichier non supportée ('{ext}'). Formats acceptés : JPG, PNG, BMP, WEBP, TIFF."
        )


def decode_and_validate_image(image_bytes: bytes, filename: str | None = None, content_type: str | None = None) -> Image.Image:
    """
    Valide le contenu binaire d'une image et la convertit en RGB (3 canaux).
    """
    if not image_bytes:
        raise ImageValidationError("Le fichier image reçu est vide.")

    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise ImageTooLargeError(
            f"L'image dépasse la taille maximale autorisée ({MAX_IMAGE_SIZE_BYTES // (1024 * 1024)} Mo)."
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.format not in {"JPEG", "PNG", "BMP", "WEBP", "TIFF"}:
                raise UnsupportedImageTypeError("Format réel non pris en charge.")
            if filename:
                ext = Path(filename).suffix.lower().strip(".")
                canonical = {"jpg": "jpeg", "tif": "tiff"}
                mime = (content_type or "").lower().split(";")[0].strip()
                kind = mime.removeprefix("image/")
                actual = img.format.lower()
                if (canonical.get(ext, ext) != actual or
                        (mime not in {"", "application/octet-stream"} and
                         canonical.get(kind, kind) != actual)):
                    raise UnsupportedImageTypeError("Extension ou type incompatible avec le contenu.")
            if img.width * img.height > 12_000_000 or max(img.size) > 8192:
                raise ImageTooLargeError("Image trop grande (12 Mpx et 8192 px par côté maximum).")
            if getattr(img, "is_animated", False):
                raise ImageValidationError("Veuillez choisir une image fixe.")
            img.verify()
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = img.convert("RGB")
            rgb_img.load()
            return rgb_img
    except (ImageValidationError, ImageTooLargeError):
        raise
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            "Le fichier fourni n'est pas une image valide ou est corrompu."
        ) from exc


def preprocess_pil_image(
    image: Image.Image,
    img_size: tuple[int, int] = INPUT_SIZE,
) -> torch.Tensor:
    """Applique le pipeline d'évaluation à une image PIL et ajoute la dimension batch."""
    rgb_img = image.convert("RGB") if image.mode != "RGB" else image
    tensor = get_eval_transform(img_size)(rgb_img)
    return tensor.unsqueeze(0)


def preprocess_image_bytes(
    image_bytes: bytes,
    img_size: tuple[int, int] = INPUT_SIZE,
) -> tuple[torch.Tensor, Image.Image]:
    """Valide les octets bruts, retourne le tenseur (1, 3, H, W) et l'image PIL RGB."""
    rgb_img = decode_and_validate_image(image_bytes)
    tensor = preprocess_pil_image(rgb_img, img_size=img_size)
    return tensor, rgb_img


def get_preprocessing_spec() -> dict[str, Any]:
    """Retourne la spécification complète du prétraitement pour /model-info et la documentation."""
    return {
        "input_size": [3, INPUT_SIZE[0], INPUT_SIZE[1]],
        "spatial_resolution": f"{INPUT_SIZE[0]}x{INPUT_SIZE[1]}",
        "color_mode": "RGB (conversion systématique L/RGBA -> RGB à 3 canaux)",
        "resize_strategy": "Resize bilinéaire direct (224x224) sans recadrage pour préserver les défauts en bordure",
        "normalization": {
            "method": "Standardisation ImageNet par canal après mise à l'échelle [0, 1]",
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
        },
        "max_upload_size_mb": MAX_IMAGE_SIZE_BYTES // (1024 * 1024),
        "accepted_formats": sorted(ALLOWED_EXTENSIONS),
    }

"""
API FastAPI de prédiction d'anomalies industrielles sur tuiles magnétiques.

Endpoints exposés :
- GET  /            : Résumé de l'API et liens utiles
- GET  /health      : Vérification de disponibilité du serveur et du modèle chargé
- GET  /model-info  : Métadonnées complètes du modèle, prétraitement, métriques et limites
- POST /predict     : Inférence sur image uploadée + Top-3 + message vulgarisé + Grad-CAM optionnel

Documentation interactive Swagger UI accessible sur : http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

try:
    from backend.model_utils import compute_gradcam_overlay_base64, load_checkpoint_model
    from backend.preprocessing import (
        ImageTooLargeError,
        ImageValidationError,
        UnsupportedImageTypeError,
        get_preprocessing_spec,
        load_class_mapping,
        preprocess_image_bytes,
        validate_upload_metadata,
    )
except ImportError:
    from model_utils import compute_gradcam_overlay_base64, load_checkpoint_model
    from preprocessing import (
        ImageTooLargeError,
        ImageValidationError,
        UnsupportedImageTypeError,
        get_preprocessing_spec,
        load_class_mapping,
        preprocess_image_bytes,
        validate_upload_metadata,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pth"
DEFAULT_MAPPING_PATH = PROJECT_ROOT / "models" / "class_mapping.json"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"


class TopPrediction(BaseModel):
    """Représentation d'une classe candidate dans le classement Top-3."""

    class_name: str = Field(..., description="Identifiant technique de la classe")
    display_name: str = Field(..., description="Libellé lisible en français")
    probability: float = Field(..., ge=0.0, le=1.0, description="Probabilité comprise entre 0 et 1")
    probability_percent: float = Field(..., ge=0.0, le=100.0, description="Probabilité en pourcentage")


class PredictResponse(BaseModel):
    """Réponse JSON complète retournée par l'endpoint POST /predict."""

    predicted_class: str
    predicted_label: str
    severity: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_percent: float = Field(..., ge=0.0, le=100.0)
    top_3: list[TopPrediction]
    probabilities: dict[str, float]
    inference_time_ms: float
    total_processing_time_ms: float
    message: str
    ai_disclaimer: str
    image_info: dict[str, Any]
    gradcam_base64: str | None = None


class HealthResponse(BaseModel):
    """Réponse de l'endpoint GET /health."""

    status: str
    model_loaded: bool
    architecture: str | None = None
    device: str
    model_path: str
    classes_count: int
    error: str | None = None


def _load_metrics_json(metrics_path: Path) -> dict[str, Any]:
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _build_user_message(
    predicted_class: str,
    display_name: str,
    confidence: float,
    mapping_cfg: dict[str, Any],
) -> str:
    """Construit un message vulgarisé clair intégrant les limites et la vigilance critique."""
    pct = round(confidence * 100.0, 1)
    if predicted_class == "defaut_critique":
        return (
            f"Le modèle classe cette image comme « {display_name} » (fissure ou cassure potentielle) "
            f"avec une confiance de {pct} %. Action recommandée : isoler la pièce pour un contrôle "
            "visuel ou non-destructif immédiat. Ce résultat reste une aide par IA à interpréter selon les limites du modèle."
        )
    if predicted_class == "defaut_superficiel":
        return (
            f"Le modèle identifie un « {display_name} » (soufflure, effilochage ou irrégularité de surface) "
            f"avec une confiance de {pct} %. Vérifier la tolérance qualité applicable ; en cas d'aspect fissuré, "
            "écarter la pièce par précaution compte tenu des limites du modèle."
        )
    # etat_normal
    caution = (
        " Attention : la confiance est modérée (< 85 %), un contrôle humain complémentaire est recommandé pour prévenir tout faux négatif sur défaut critique."
        if confidence < 0.85
        else " Maintenir une vigilance périodique sur les micro-fissures peu contrastées, compte tenu des limites du modèle."
    )
    return (
        f"Le modèle classe cette surface comme « {display_name} » avec une confiance de {pct} %. "
        f"Aucune anomalie majeure n'est détectée automatiquement.{caution}"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle Deep Learning et ses métadonnées une seule fois au démarrage."""
    model_path = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH))).resolve()
    mapping_path = Path(os.getenv("MAPPING_PATH", str(DEFAULT_MAPPING_PATH))).resolve()
    metrics_path = Path(os.getenv("METRICS_PATH", str(DEFAULT_METRICS_PATH))).resolve()
    device_name = os.getenv("INFERENCE_DEVICE", "cpu")
    device = torch.device(device_name)

    app.state.model_path = str(model_path)
    app.state.device = str(device)
    app.state.model_loaded = False
    app.state.load_error = None
    app.state.model = None
    app.state.checkpoint_meta = {}
    app.state.class_mapping = load_class_mapping(mapping_path) if mapping_path.exists() else {}
    app.state.metrics_data = _load_metrics_json(metrics_path)

    try:
        model, ckpt_meta = load_checkpoint_model(model_path, device=device)
        app.state.model = model
        app.state.checkpoint_meta = ckpt_meta
        app.state.model_loaded = True
        print(f"[API] Modèle chargé une seule fois depuis {model_path} sur {device}.")
    except Exception as exc:
        app.state.load_error = str(exc)
        print(f"[API][ERREUR] Échec chargement modèle ({model_path}) : {exc}")

    yield

    # Libération propre à l'arrêt
    app.state.model = None


app = FastAPI(
    title="API Classification d'Anomalies Industrielles",
    description=(
        "API REST FastAPI pour la classification d'anomalies sur surfaces de tuiles magnétiques "
        "(etat_normal, defaut_superficiel, defaut_critique) avec explicabilité Grad-CAM."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Général"])
def root() -> dict[str, Any]:
    """Point d'entrée racine fournissant les liens vers la documentation et les endpoints."""
    return {
        "application": "Inspection Industrielle IA — Classification d'Anomalies",
        "team": "Equipe_Projet3_MagneticTile",
        "docs_url": "/docs",
        "endpoints": {
            "health": "/health",
            "model_info": "/model-info",
            "predict": "/predict",
        },
    }


@app.get("/health", response_model=HealthResponse, tags=["Supervision"])
def health() -> HealthResponse:
    """Vérifie la santé du serveur FastAPI et la disponibilité du modèle en mémoire."""
    loaded = bool(getattr(app.state, "model_loaded", False) and app.state.model is not None)
    ckpt_meta = getattr(app.state, "checkpoint_meta", {}) or {}
    mapping = getattr(app.state, "class_mapping", {}) or {}
    class_names = ckpt_meta.get("class_names") or mapping.get("class_names") or []

    return HealthResponse(
        status="healthy" if loaded else "degraded",
        model_loaded=loaded,
        architecture=ckpt_meta.get("architecture"),
        device=getattr(app.state, "device", "cpu"),
        model_path=getattr(app.state, "model_path", str(DEFAULT_MODEL_PATH)),
        classes_count=len(class_names),
        error=getattr(app.state, "load_error", None),
    )


@app.get("/model-info", tags=["Supervision"])
def model_info() -> dict[str, Any]:
    """Retourne les informations détaillées sur le modèle, le prétraitement, les métriques et les limites."""
    if not getattr(app.state, "model_loaded", False) or app.state.model is None:
        raise HTTPException(
            status_code=500,
            detail=f"Le modèle n'est pas chargé : {getattr(app.state, 'load_error', 'Erreur inconnue')}",
        )

    ckpt_meta = app.state.checkpoint_meta
    mapping = app.state.class_mapping
    metrics_data = app.state.metrics_data

    class_names = ckpt_meta.get("class_names") or mapping.get("class_names", [])
    display_names = ckpt_meta.get("display_names") or mapping.get("display_names", {})
    descriptions = mapping.get("descriptions", {})
    folder_to_target = mapping.get("folder_to_target", {})

    active_arch = ckpt_meta.get("architecture", "resnet18_improved")
    test_metrics = ckpt_meta.get("test_metrics") or metrics_data.get("models", {}).get(active_arch, {}).get("test_metrics", {})

    return {
        "framework": ckpt_meta.get("framework", "PyTorch"),
        "pytorch_version": metrics_data.get("pytorch_version", torch.__version__),
        "architecture": active_arch,
        "architecture_description": metrics_data.get(
            "active_architecture_label",
            "ResNet-18 pré-entraîné ImageNet (Transfer Learning + Fine-Tuning + régularisation Dropout)",
        ),
        "baseline_comparison": metrics_data.get("models", {}).get("baseline_cnn", {}).get("test_metrics", {}),
        "classes": [
            {
                "id": idx,
                "name": cls_name,
                "display_name": display_names.get(cls_name, cls_name),
                "description": descriptions.get(cls_name, ""),
                "source_folders": [k for k, v in folder_to_target.items() if v == cls_name],
            }
            for idx, cls_name in enumerate(class_names)
        ],
        "preprocessing": get_preprocessing_spec(),
        "test_metrics": test_metrics,
        "inference_time_ms_cpu": ckpt_meta.get("inference_time_ms_cpu"),
        "dataset_summary": metrics_data.get("dataset", {}),
        "limitations": metrics_data.get(
            "limitations",
            [
                "Risque de faux négatif sur défaut critique peu contrasté : maintenir un contrôle humain de sécurité.",
                "Prototype académique d'aide à la décision entraîné sur tuiles magnétiques uniquement.",
            ],
        ),
        "ai_notice": "Toutes les prédictions sont produites par un modèle d'intelligence artificielle (apprentissage profond).",
    }


@app.post("/predict", response_model=PredictResponse, tags=["Inférence"])
async def predict(
    file: UploadFile = File(..., description="Image industrielle à analyser (JPG, PNG, BMP, WEBP, TIFF)"),
    include_gradcam: bool = Query(
        default=True,
        description="Génère une carte d'activation Grad-CAM superposée encodée en PNG base64",
    ),
) -> PredictResponse:
    """
    Reçoit une image uploadée, applique le prétraitement canonique, exécute l'inférence
    avec le modèle chargé en mémoire et retourne la classe prédite, la confiance,
    le Top-3, la latence et la carte Grad-CAM optionnelle.
    """
    if not getattr(app.state, "model_loaded", False) or app.state.model is None:
        raise HTTPException(
            status_code=500,
            detail="Service indisponible : le modèle Deep Learning n'est pas chargé.",
        )

    t_start = time.perf_counter()

    try:
        validate_upload_metadata(file.filename, file.content_type)
        image_bytes = await file.read()
        tensor, rgb_image = preprocess_image_bytes(image_bytes)
    except UnsupportedImageTypeError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except (ImageValidationError, ImageTooLargeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur interne lors de la lecture ou du prétraitement de l'image : {exc}",
        ) from exc

    try:
        model: torch.nn.Module = app.state.model
        ckpt_meta = app.state.checkpoint_meta
        mapping = app.state.class_mapping
        device = torch.device(app.state.device)

        class_names: list[str] = ckpt_meta.get("class_names") or mapping.get("class_names", [])
        display_names: dict[str, str] = ckpt_meta.get("display_names") or mapping.get("display_names", {})
        severity_levels: dict[str, str] = mapping.get("severity_levels", {})

        input_tensor = tensor.to(device)

        t_inf0 = time.perf_counter()
        with torch.no_grad():
            logits = model(input_tensor)
            probs = F.softmax(logits, dim=1)[0].cpu().tolist()
        t_inf1 = time.perf_counter()
        inference_ms = round((t_inf1 - t_inf0) * 1000.0, 2)

        indexed_probs = sorted(
            enumerate(probs),
            key=lambda item: item[1],
            reverse=True,
        )
        best_idx, best_prob = indexed_probs[0]
        predicted_class = class_names[best_idx]
        predicted_label = display_names.get(predicted_class, predicted_class)
        severity = severity_levels.get(predicted_class, "À vérifier")

        top_3 = [
            TopPrediction(
                class_name=class_names[idx],
                display_name=display_names.get(class_names[idx], class_names[idx]),
                probability=round(float(prob), 4),
                probability_percent=round(float(prob) * 100.0, 2),
            )
            for idx, prob in indexed_probs[:3]
        ]

        prob_dict = {
            class_names[idx]: round(float(prob), 4)
            for idx, prob in enumerate(probs)
        }

        gradcam_b64: str | None = None
        if include_gradcam:
            arch_name = ckpt_meta.get("architecture", "resnet18_improved")
            gradcam_b64 = compute_gradcam_overlay_base64(
                model=model,
                arch_name=arch_name,
                input_tensor=input_tensor,
                original_image=rgb_image,
                target_class_idx=best_idx,
            )

        t_end = time.perf_counter()
        total_ms = round((t_end - t_start) * 1000.0, 2)

        return PredictResponse(
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            severity=severity,
            confidence=round(float(best_prob), 4),
            confidence_percent=round(float(best_prob) * 100.0, 2),
            top_3=top_3,
            probabilities=prob_dict,
            inference_time_ms=inference_ms,
            total_processing_time_ms=total_ms,
            message=_build_user_message(predicted_class, predicted_label, float(best_prob), mapping),
            ai_disclaimer="Prédiction générée par une intelligence artificielle (PyTorch ResNet-18). Ne remplace pas un contrôle qualité humain certifié.",
            image_info={
                "filename": file.filename or "image_upload",
                "width": rgb_image.width,
                "height": rgb_image.height,
                "original_size_bytes": len(image_bytes),
            },
            gradcam_base64=gradcam_b64,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur interne lors de l'inférence Deep Learning : {exc}",
        ) from exc

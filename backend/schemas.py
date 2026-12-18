"""HTTP contracts shared by prediction, history and operator review."""
from typing import Any, Literal

from pydantic import BaseModel, Field

Label = Literal["etat_normal", "defaut_superficiel", "defaut_critique"]


class TopPrediction(BaseModel):
    """Représentation d'une classe candidate dans le classement Top-3."""

    class_name: str = Field(..., description="Identifiant technique de la classe")
    display_name: str = Field(..., description="Libellé lisible en français")
    probability: float = Field(..., ge=0.0, le=1.0, description="Probabilité comprise entre 0 et 1")
    probability_percent: float = Field(..., ge=0.0, le=100.0, description="Probabilité en pourcentage")


class PredictResponse(BaseModel):
    """Réponse JSON complète retournée par l'endpoint POST /predict."""

    id: int
    created_at: str
    predicted_class: Label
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
    classes_count: int
    error: str | None = None



class Feedback(BaseModel):
    status: Literal["correct", "incorrect"]
    true_class: Label | None = None
    comment: str = Field(default="", max_length=500)


class Summary(BaseModel):
    id: int
    created_at: str
    filename: str
    predicted_class: Label
    predicted_label: str
    confidence: float
    inference_time_ms: float
    total_processing_time_ms: float
    feedback_status: str | None = None
    feedback_true_class: str | None = None
    feedback_comment: str | None = None


class Detail(Summary):
    top_3: list[TopPrediction]
    message: str | None = None
    original_base64: str | None = None
    gradcam_base64: str | None = None
    architecture: str | None = None


class History(BaseModel):
    total: int
    items: list[Summary]


class Day(BaseModel):
    day: str
    count: int


class Stats(BaseModel):
    total: int
    counts: dict[Label, int]
    average_ms: float | None
    timeline: list[Day]


class ModelInfo(BaseModel):
    framework: str
    pytorch_version: str
    architecture: str
    architecture_description: str
    classes: list[dict[str, Any]]
    preprocessing: dict[str, Any]
    test_metrics: dict[str, Any]
    baseline_comparison: dict[str, Any]
    dataset_summary: dict[str, Any]
    limitations: list[str]
    ai_notice: str
    mapping_note: str
    inference_time_ms_cpu: float | None
    models: dict[str, Any]

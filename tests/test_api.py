"""
Tests automatisés pytest pour l'API FastAPI d'inspection d'anomalies industrielles.

Couvre :
- GET / et documentation Swagger /docs & /openapi.json
- GET /health
- GET /model-info
- POST /predict (images réelles de samples/, image niveaux de gris, option Grad-CAM)
- Gestion des erreurs HTTP : 400 (corrompu/vide/trop grand), 415 (type invalide),
  422 (champ manquant), 500 (modèle non disponible).
"""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import app  # noqa: E402

VALID_CLASSES = {"etat_normal", "defaut_superficiel", "defaut_critique"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Client de test déclenchant le cycle de vie lifespan (chargement unique du modèle)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATABASE_PATH", str(tmp_path_factory.mktemp("api") / "test.db"))
        with TestClient(app) as test_client:
            yield test_client


def test_root_and_swagger_docs(client: TestClient) -> None:
    resp_root = client.get("/")
    assert resp_root.status_code == 200
    assert resp_root.json()["docs_url"] == "/docs"

    resp_docs = client.get("/docs")
    assert resp_docs.status_code == 200

    resp_schema = client.get("/openapi.json")
    assert resp_schema.status_code == 200
    paths = resp_schema.json()["paths"]
    assert "/health" in paths
    assert "/model-info" in paths
    assert "/predict" in paths


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["classes_count"] == 3
    assert data["architecture"] in {"resnet18_improved", "baseline_cnn"}


def test_model_info_endpoint(client: TestClient) -> None:
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["framework"] == "PyTorch"
    assert len(data["classes"]) == 3
    assert {c["name"] for c in data["classes"]} == VALID_CLASSES
    assert data["preprocessing"]["input_size"] == [3, 224, 224]
    assert "mean" in data["preprocessing"]["normalization"]
    assert "std" in data["preprocessing"]["normalization"]
    assert len(data["limitations"]) >= 1
    assert any("critique" in lim.lower() or "faux négatif" in lim.lower() for lim in data["limitations"])


@pytest.mark.parametrize("sample_name", ["exemple_1.jpg", "exemple_2.jpg", "exemple_3.jpg"])
def test_predict_real_samples(client: TestClient, sample_name: str) -> None:
    sample_path = PROJECT_ROOT / "samples" / sample_name
    assert sample_path.exists(), f"Échantillon manquant : {sample_path}"

    with sample_path.open("rb") as f:
        response = client.post(
            "/predict",
            files={"file": (sample_name, f, "image/jpeg")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["predicted_class"] == {
        "exemple_1.jpg": "defaut_critique", "exemple_2.jpg": "etat_normal",
        "exemple_3.jpg": "defaut_superficiel",
    }[sample_name]
    assert 0.0 <= payload["confidence"] <= 1.0
    assert len(payload["top_3"]) == 3
    assert sum(item["probability"] for item in payload["top_3"]) == pytest.approx(1.0, abs=0.01)
    assert payload["inference_time_ms"] > 0.0
    assert len(payload["message"]) > 15
    assert payload["gradcam_base64"] is not None

    # Vérifier que le Grad-CAM renvoyé est bien une image PNG décodable
    decoded = base64.b64decode(payload["gradcam_base64"])
    with Image.open(io.BytesIO(decoded)) as cam_img:
        assert cam_img.format == "PNG"


def test_predict_grayscale_without_gradcam(client: TestClient) -> None:
    img = Image.new("L", (256, 256), color=128)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    response = client.post(
        "/predict?include_gradcam=false",
        files={"file": ("tuile_gray.png", buf, "image/png")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["predicted_class"] in VALID_CLASSES
    assert payload["gradcam_base64"] is None


def test_predict_rejects_unsupported_media_type_415(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("rapport.txt", b"contenu texte non image", "text/plain")},
    )
    assert response.status_code == 415


def test_predict_rejects_corrupted_image_400(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("corrompue.jpg", b"not-a-valid-jpeg-stream", "image/jpeg")},
    )
    assert response.status_code == 400


def test_predict_rejects_empty_file_400(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("vide.jpg", b"", "image/jpeg")},
    )
    assert response.status_code == 400


def test_predict_rejects_oversized_file_400(client: TestClient) -> None:
    oversized = b"\xff\xd8\xff" + (b"\x00" * (10 * 1024 * 1024 + 64))
    response = client.post(
        "/predict",
        files={"file": ("trop_grand.jpg", oversized, "image/jpeg")},
    )
    assert response.status_code == 400


def test_predict_missing_file_returns_422(client: TestClient) -> None:
    response = client.post("/predict")
    assert response.status_code == 422


def test_predict_when_model_unloaded_returns_500(client: TestClient) -> None:
    prev_loaded = app.state.model_loaded
    app.state.model_loaded = False
    try:
        img = Image.new("RGB", (64, 64), color=(100, 100, 100))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        buf.seek(0)

        response = client.post(
            "/predict",
            files={"file": ("ok.jpg", buf, "image/jpeg")},
        )
        assert response.status_code == 500
    finally:
        app.state.model_loaded = prev_loaded

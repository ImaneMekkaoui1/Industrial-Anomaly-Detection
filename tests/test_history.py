import csv
import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.app import app

ROOT = Path(__file__).resolve().parents[1]


def test_history_round_trip(tmp_path, monkeypatch):
    db = tmp_path / "fresh.db"
    monkeypatch.setenv("DATABASE_PATH", str(db))
    with TestClient(app) as c:
        empty = c.get("/stats").json()
        assert empty["total"] == 0 and not empty["timeline"] and empty["average_ms"] is None
        entries = []
        for i in range(1, 4):
            img = (ROOT / f"samples/exemple_{i}.jpg").read_bytes()
            res = c.post("/predict?include_gradcam=false",
                         files={"file": (f"+tile{i}.jpg", img, "image/jpeg")})
            assert res.status_code == 200, res.text
            entries.append(res.json())
        stats = c.get("/stats").json()
        assert list(stats["counts"].values()) == [1, 1, 1]
        assert sum(v["count"] for v in stats["timeline"]) == stats["total"] == 3
        assert stats["average_ms"] == sum(r["total_processing_time_ms"] for r in entries) / 3
        pk = entries[0]["id"]
        url = f"/history/{pk}"
        assert c.get(url).json()["original_base64"]
        day = entries[0]["created_at"][:10]
        filters = dict(start=day, end=day, label="defaut_critique", q="tile1")
        assert c.get("/history", params=filters).json()["total"] == 1
        assert c.get("/history?limit=1&offset=2").json()["items"][0]["id"] == pk
        assert not c.get("/history?end=1999-12-31").json()["items"]
        assert c.get("/history?start=2026-01-01&end=2020-01-01").status_code == 422
        assert c.get("/history/999").status_code == c.get("/export.csv?id=999").status_code == 404
        review = {"status": "incorrect", "true_class": "defaut_critique"}
        assert c.put(url + "/feedback", json=review).status_code == 422
        review.update(true_class="defaut_superficiel", comment="=1+1")
        assert c.put(url + "/feedback", json=review).status_code == 200
        response = c.get("/export.csv", params=filters)
        rows = list(csv.DictReader(io.StringIO(response.text.lstrip("\ufeff"))))
        assert len(rows) == 1 and rows[0]["feedback_comment"] == "'=1+1"
        assert rows[0]["filename"] == "'+tile1.jpg"
        assert c.get(f"/export.csv?id={pk}").content == response.content
    with TestClient(app) as c:
        assert c.get(url).json()["feedback_true_class"] == "defaut_superficiel"
        assert c.put(url + "/feedback", json={"status": "correct"}).json()["feedback_true_class"] == "defaut_critique"
        assert c.get("/stats").json() == stats


def test_invalid_and_missing_model(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "bad.db"))
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pth"))
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.get("/model-info").status_code == 500
        assert c.get("/stats").json()["total"] == 0


def test_content_and_type(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "format.db"))
    with TestClient(app) as c:
        data = io.BytesIO()
        Image.new("RGB", (30, 30)).save(data, format="GIF")
        for name in ("input.jpg", "input.txt"):
            assert c.post("/predict", files={"file": (name, data.getvalue(), "image/jpeg")}).status_code == 415
        assert c.get("/stats").json()["total"] == 0
        image = (ROOT / "samples/exemple_1.jpg").read_bytes()
        assert c.post("/predict", files={"file": ("fake.png", image, "image/png")}).status_code == 415
        assert c.get("/assets/unknown").status_code == 404
        assert "access-control-allow-origin" not in c.get("/health", headers={"Origin": "https://other.invalid"}).headers

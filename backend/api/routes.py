from datetime import date

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

from backend.preprocessing import MAX_IMAGE_SIZE_BYTES, get_preprocessing_spec
from backend.schemas import (Detail, Feedback, HealthResponse, History, Label, ModelInfo,
                             PredictResponse, Stats, Summary)

router = APIRouter()


def ready(request: Request):
    state = request.app.state
    if not state.model_loaded:
        raise HTTPException(500, "Modèle indisponible. Consultez l’état du service.")
    return state.predictor


@router.get("/")
def root():
    return {"application": "TileVision AI", "docs_url": "/docs"}


@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    state = request.app.state
    loaded = state.model_loaded
    return dict(status="healthy" if loaded else "degraded", model_loaded=loaded,
                architecture=state.predictor.meta["architecture"] if loaded else None,
                classes_count=len(state.mapping["class_names"]), device=state.device,
                error=None if loaded else "Chargement du modèle impossible")


@router.get("/model-info", response_model=ModelInfo)
def model_info(request: Request, predictor=Depends(ready)):
    state = request.app.state
    mapping, metrics = state.mapping, state.metrics
    arch = predictor.meta["architecture"]
    models = metrics["models"]
    return dict(framework="PyTorch", pytorch_version=metrics["pytorch_version"],
                architecture=arch, architecture_description=models[arch]["architecture_label"],
                classes=[dict(id=i, name=k, display_name=mapping["display_names"][k],
                              description=mapping["descriptions"][k],
                              source_folders=[f for f, v in mapping["folder_to_target"].items() if v == k])
                         for i, k in enumerate(mapping["class_names"])],
                preprocessing=get_preprocessing_spec(), test_metrics=predictor.meta["test_metrics"],
                baseline_comparison=models["baseline_cnn"]["test_metrics"],
                inference_time_ms_cpu=predictor.meta["inference_time_ms_cpu"],
                dataset_summary={k: v for k, v in metrics["dataset"].items() if k != "dataset_root"},
                models=models, mapping_note=mapping["mapping_note"], limitations=metrics["limitations"],
                ai_notice="Prédictions produites par une intelligence artificielle. Validation humaine nécessaire.")


@router.post("/predict", response_model=PredictResponse)
def predict(request: Request, file: UploadFile = File(...), include_gradcam: bool = True,
            predictor=Depends(ready)):
    """Analyse et enregistre une image. La confiance est un score softmax."""
    return predictor.predict(file.file.read(MAX_IMAGE_SIZE_BYTES + 1), file.filename,
                             file.content_type, include_gradcam, request.app.state.store)


def filters(q: str = Query("", max_length=150), label: Label | None = None,
            start: date | None = None, end: date | None = None):
    if start and end and start > end:
        raise HTTPException(422, "Période invalide.")
    clauses, args = [], []
    for expr, value in (("instr(lower(filename),lower(?)) > 0", q.strip()),
                        ("predicted_class=?", label), ("created_at>=?", start),
                        ("created_at<=?", f"{end}Z" if end else None)):
        if value:
            clauses.append(expr)
            args.append(str(value))
    return ("WHERE " + " AND ".join(clauses) if clauses else "", args)


@router.get("/history", response_model=History)
def history(request: Request, query=Depends(filters), limit: int = Query(25, ge=1, le=100),
            offset: int = Query(0, ge=0)):
    return request.app.state.store.search(query, limit, offset)


@router.get("/history/{pk}", response_model=Detail)
def detail(request: Request, pk: int):
    row = request.app.state.store.detail(pk)
    if not row:
        raise HTTPException(404, "Inspection introuvable.")
    return row


@router.put("/history/{pk}/feedback", response_model=Summary)
def feedback(request: Request, pk: int, review: Feedback):
    try:
        row = request.app.state.store.review(pk, review)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not row:
        raise HTTPException(404, "Inspection introuvable.")
    return row


@router.get("/stats", response_model=Stats)
def stats(request: Request):
    state = request.app.state
    return state.store.stats(state.mapping["class_names"])


@router.get("/export.csv", response_class=StreamingResponse)
def export(request: Request, query=Depends(filters), id: int | None = None):
    store = request.app.state.store
    if id is not None:
        query = ("WHERE id=?", [id])
        if not store.search(query)["total"]:
            raise HTTPException(404, "Inspection introuvable.")
    return StreamingResponse(store.export(query), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="tilevision.csv"'})


@router.get("/assets/{name}", response_class=FileResponse)
def asset(request: Request, name: str):
    allowed = {"example_cam.png": "results", "confusion_matrix.png": "results", "training_curves.png": "results",
               **{f"exemple_{i}.jpg": "samples" for i in (1, 2, 3)}}
    if name not in allowed:
        raise HTTPException(404, "Illustration inconnue.")
    return FileResponse(request.app.state.root / allowed[name] / name)

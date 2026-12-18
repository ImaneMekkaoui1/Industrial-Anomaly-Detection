"""One model per process. Serialize forward passes while Grad-CAM hooks exist."""
import base64
import io
import threading
import time
from pathlib import Path

import torch

from backend.model_utils import compute_gradcam_overlay_base64, load_checkpoint_model
from backend.preprocessing import (IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE,
                                   decode_and_validate_image, preprocess_pil_image, validate_upload_metadata)

ADVICE = {
    "etat_normal": "Aucune anomalie visible selon le modèle. Maintenez le contrôle visuel.",
    "defaut_superficiel": "Une irrégularité de surface est possible. Vérifiez son étendue et la tolérance applicable.",
    "defaut_critique": "Une fissure ou une cassure est possible. Isolez la pièce pour un contrôle humain.",
}


class Predictor:
    def __init__(self, path, mapping, device):
        self.model, meta = load_checkpoint_model(path, device)
        if (meta["class_names"] != mapping["class_names"] or
                meta["normalization_mean"] != IMAGENET_MEAN or
                meta["normalization_std"] != IMAGENET_STD or
                tuple(meta["input_size"]) != INPUT_SIZE):
            raise ValueError("Checkpoint incompatible avec le prétraitement ou les classes")
        self.device, self.mapping, self.meta = device, mapping, meta
        self.lock = threading.Lock()

    def predict(self, data, filename, mime, explain, store):
        start = time.perf_counter()
        validate_upload_metadata(filename, mime)
        image = decode_and_validate_image(data, filename, mime)
        tensor = preprocess_pil_image(image)
        names = self.meta["class_names"]
        arch = self.meta["architecture"]
        width, height = image.size
        image.thumbnail((1600, 1600))
        with self.lock:
            tensor = tensor.to(self.device)
            t0 = time.perf_counter()
            with torch.no_grad():
                probs = self.model(tensor).softmax(1)[0].cpu().tolist()
            duration = (time.perf_counter() - t0) * 1000
            order = sorted(range(len(names)), key=probs.__getitem__, reverse=True)
            overlay = compute_gradcam_overlay_base64(
                self.model, arch, tensor, image, order[0]) if explain else None
        top = [dict(class_name=names[i], display_name=self.mapping["display_names"][names[i]],
                    probability=round(probs[i], 6), probability_percent=round(100 * probs[i], 2))
               for i in order]
        best = top[0]
        label = best["class_name"]
        message = ADVICE[label]
        if best["probability"] < 0.85:
            message += " Confiance limitée, une seconde lecture est recommandée."
        # Persist a portable, metadata-free preview, including for TIFF uploads.
        image_info = dict(filename=Path(filename).name[:240], width=width,
                          height=height, original_size_bytes=len(data))
        preview = io.BytesIO()
        image.save(preview, format="PNG")
        result = dict(predicted_class=label, predicted_label=best["display_name"],
                      severity=self.mapping["severity_levels"][label],
                      confidence=best["probability"], confidence_percent=best["probability_percent"],
                      top_3=top, probabilities={t["class_name"]: t["probability"] for t in top},
                      inference_time_ms=round(duration, 3),
                      total_processing_time_ms=round((time.perf_counter() - start) * 1000, 3),
                      message=message, ai_disclaimer="Prédiction par IA à valider par un opérateur.",
                      image_info=image_info, gradcam_base64=overlay)
        return store.save(result, preview.getvalue(),
                          base64.b64decode(overlay) if overlay else None, arch)

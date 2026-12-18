"""Replay both checkpoints on the original partition. Never train or select on test."""
import argparse
import base64
import hashlib
import json
import shutil
from pathlib import Path
from PIL import Image

import pandas as pd
import torch
from torch.utils.data import DataLoader

from backend.model_utils import load_checkpoint_model, compute_gradcam_overlay_base64
from backend.preprocessing import get_eval_transform, load_class_mapping
from train import (MagneticTileDataset, discover_dataset_samples, evaluate_model_on_loader,
                   make_stratified_splits, resolve_dataset_dir, set_global_seed, PROJECT_ROOT)

OUT = PROJECT_ROOT / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir")
    args = parser.parse_args()
    cfg = load_class_mapping()
    metrics = json.loads((PROJECT_ROOT / "models/metrics.json").read_text())
    set_global_seed(metrics["seed"])
    names = cfg["class_names"]
    df, stats = discover_dataset_samples(resolve_dataset_dir(args.data_dir), cfg)
    partitions = make_stratified_splits(df, metrics["seed"])
    manifest = pd.concat([part.assign(split=key) for part, key in
                          zip(partitions, ["train", "val", "test"])])
    if stats["raw_folder_counts"] != metrics["dataset"]["raw_folder_counts"]:
        raise ValueError("Dataset distribution differs from the recorded run")
    target = OUT / "split.csv"
    content = manifest.drop(columns="filepath").to_csv(index=False, lineterminator="\n")
    if target.exists() and target.read_text() != content:
        raise ValueError("Split or file hashes differ from results/split.csv")
    test = partitions[-1]
    dataset = MagneticTileDataset(test, get_eval_transform())
    loader = DataLoader(dataset, batch_size=16, shuffle=False)
    audit = {"torch": str(torch.__version__), "seed": metrics["seed"], "test_size": len(test)}
    for key in ["baseline_model_file", "best_model_file"]:
        path = PROJECT_ROOT / metrics[key]
        model, meta = load_checkpoint_model(path)
        arch = meta["architecture"]
        report = evaluate_model_on_loader(model, loader, torch.nn.CrossEntropyLoss(),
                                          torch.device("cpu"), names)
        scores = {k: report[k] for k in ("accuracy", "macro_f1", "critical_recall",
                                         "confusion_matrix", "per_class_report")}
        for source in [meta["test_metrics"], metrics["models"][arch]["test_metrics"]]:
            if any(source[k] != v for k, v in scores.items()):
                raise ValueError(f"{arch} differs from recorded metrics: {scores}")
        audit[arch] = dict(scores, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        print(arch, scores)
    sample = PROJECT_ROOT / "samples/exemple_1.jpg"
    with Image.open(sample) as original:
        tensor = get_eval_transform()(original.convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            predicted = int(model(tensor).argmax())
        cam = compute_gradcam_overlay_base64(model, arch, tensor, original, predicted)
        (OUT / "example_cam.png").write_bytes(base64.b64decode(cam))
    target.write_text(content)
    errors = OUT / "errors"
    errors.mkdir(exist_ok=True)
    audit["errors"] = []
    for i, (truth, pred) in enumerate(zip(report["y_true"], report["y_pred"])):
        if truth == pred:
            continue
        row = test.iloc[i]
        image = Path(row.filepath)
        tensor = dataset[i][0].unsqueeze(0)
        with torch.no_grad():
            prob = model(tensor).softmax(1)[0]
        if int(prob.argmax()) != pred:
            raise ValueError("Unexpected difference between batched and single inference")
        with Image.open(image) as original:
            cam = compute_gradcam_overlay_base64(model, arch, tensor, original, pred)
        shutil.copyfile(image, errors / image.name)
        (errors / f"{image.stem}.png").write_bytes(base64.b64decode(cam))
        audit["errors"].append(dict(filename=image.name, category=row.raw_category,
                                    actual=names[truth], predicted=names[pred],
                                    confidence=round(float(prob[pred]), 5)))
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit["errors"])


if __name__ == "__main__":
    main()

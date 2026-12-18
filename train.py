"""
Script d'entraînement, d'évaluation et de comparaison de modèles Deep Learning
pour le projet « Classification d'anomalies industrielles » (Magnetic Tile Surface Defects).

Ce script :
1. Télécharge/localise le dataset via kagglehub (avec fallback local).
2. Exclut les masques de segmentation (.png) et documente leur présence.
3. Mappe les 6 dossiers bruts vers les 3 classes cibles :
   - etat_normal
   - defaut_superficiel
   - defaut_critique
4. Réalise un split stratifié reproductible (seed=42) train / val / test sans fuite.
5. Entraîne :
   - Modèle de référence : BaselineCNN (CNN léger from scratch)
   - Modèle amélioré : ResNet-18 pré-entraîné (Transfer Learning, fine-tuning,
     poids de classes, augmentation de données, régularisation Dropout/Weight Decay)
6. Sauvegarde models/baseline_model.pth, models/best_model.pth, models/metrics.json,
   results/comparison.csv, results/confusion_matrix.png, results/training_curves.png
   et des échantillons réels de test dans samples/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any

import kagglehub
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset

from backend.model_utils import build_model
from backend.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    get_eval_transform,
    get_preprocessing_spec,
    get_train_transform,
    load_class_mapping,
)

matplotlib.use("Agg")

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
SAMPLES_DIR = PROJECT_ROOT / "samples"
ASSETS_DIR = RESULTS_DIR

DATASET_SLUG = "alex000kim/magnetic-tile-surface-defects"
LOCAL_CACHE_GLOB = Path.home() / ".cache" / "kagglehub" / "datasets" / "alex000kim" / "magnetic-tile-surface-defects"


def set_global_seed(seed: int = SEED) -> None:
    """Fixe les graines aléatoires pour garantir la reproductibilité complète."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_training_device() -> torch.device:
    """Sélectionne le meilleur accélérateur disponible (MPS sur Apple Silicon, CUDA, sinon CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dataset_dir(custom_dir: str | None = None) -> Path:
    """
    Télécharge le dataset via kagglehub ou bascule automatiquement vers un cache local
    si le téléchargement réseau est indisponible.
    """
    if custom_dir:
        candidate = Path(custom_dir).expanduser().resolve()
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Dossier dataset spécifié introuvable : {candidate}")

    # Fallback local si déjà présent dans ~/.cache/kagglehub ou ./data
    local_data = PROJECT_ROOT / "data" / "magnetic-tile-surface-defects"
    if local_data.exists() and any(local_data.glob("MT_*")):
        print(f"[DATA] Utilisation du dataset local : {local_data}")
        return local_data

    cached = LOCAL_CACHE_GLOB / "versions" / "1"
    if cached.is_dir():
        return cached
    try:
        downloaded = Path(kagglehub.dataset_download(DATASET_SLUG + "/versions/1"))
        print(f"[DATA] Dataset prêt via kagglehub : {downloaded}")
        return downloaded
    except Exception as exc:
        if LOCAL_CACHE_GLOB.exists():
            versions = sorted(LOCAL_CACHE_GLOB.glob("versions/*"))
            if versions:
                print(f"[DATA] Fallback cache local kagglehub : {versions[-1]} ({exc})")
                return versions[-1]
        raise RuntimeError(f"Impossible de localiser ou télécharger le dataset : {exc}") from exc


def discover_dataset_samples(
    dataset_root: Path,
    mapping_cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Inspecte récursivement les sous-dossiers d'images, exclut les masques PNG,
    vérifie l'absence de doublons MD5 et retourne le DataFrame indexé.
    """
    folder_to_target: dict[str, str] = mapping_cfg["folder_to_target"]
    label2id: dict[str, int] = mapping_cfg["label2id"]

    records: list[dict[str, Any]] = []
    raw_folder_counts: Counter[str] = Counter()
    excluded_masks_count = 0
    seen_hashes: set[str] = set()
    duplicate_hashes = 0

    for subdir in sorted(dataset_root.iterdir()):
        if not subdir.is_dir():
            continue
        raw_cat = subdir.name
        if raw_cat not in folder_to_target:
            print(f"[WARN] Dossier ignoré (non mappé) : {raw_cat}")
            continue

        imgs_dir = subdir / "Imgs" if (subdir / "Imgs").is_dir() else subdir
        for file_path in sorted(imgs_dir.iterdir()):
            if not file_path.is_file():
                continue
            ext = file_path.suffix.lower()
            if ext == ".png":
                # Les fichiers .png dans ce dataset sont des masques de segmentation binaire
                excluded_masks_count += 1
                continue
            if ext not in {".jpg", ".jpeg", ".bmp"}:
                continue

            digest = hashlib.md5(file_path.read_bytes()).hexdigest()
            if digest in seen_hashes:
                duplicate_hashes += 1
                continue
            seen_hashes.add(digest)

            target_name = folder_to_target[raw_cat]
            target_id = label2id[target_name]
            raw_folder_counts[raw_cat] += 1
            records.append(
                {
                    "filepath": str(file_path),
                    "filename": file_path.name,
                    "raw_category": raw_cat,
                    "target_class": target_name,
                    "label": target_id,
                    "md5": digest,
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(f"Aucune image valide trouvée dans {dataset_root}")

    stats = {
        "source": DATASET_SLUG,
        "total_images_used": int(len(df)),
        "excluded_png_masks": int(excluded_masks_count),
        "duplicate_images_removed": int(duplicate_hashes),
        "raw_folder_counts": dict(sorted(raw_folder_counts.items())),
        "target_class_counts": {
            cls_name: int((df["target_class"] == cls_name).sum())
            for cls_name in mapping_cfg["class_names"]
        },
    }
    return df, stats


class MagneticTileDataset(Dataset):
    """Dataset PyTorch chargeant les images de tuiles magnétiques et les convertissant en RGB."""

    def __init__(self, df: pd.DataFrame, transform: Any = None) -> None:
        self.filepaths = df["filepath"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.filepaths[idx]) as img:
            rgb_img = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb_img)
        else:
            tensor = get_eval_transform(INPUT_SIZE)(rgb_img)
        return tensor, self.labels[idx]


def make_stratified_splits(
    df: pd.DataFrame,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split stratifié 70% train / 15% validation / 15% test sur les 6 sous-catégories
    brutes (`raw_category`), assurant la proportionnalité de chaque défaut physique
    et des 3 classes cibles sans aucune fuite de données.
    """
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=seed,
        stratify=df["raw_category"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df["raw_category"],
    )

    # Contrôle strict d'absence de chevauchement entre les ensembles
    train_paths = set(train_df["filepath"])
    val_paths = set(val_df["filepath"])
    test_paths = set(test_df["filepath"])
    assert train_paths.isdisjoint(val_paths), "Fuite détectée entre train et val !"
    assert train_paths.isdisjoint(test_paths), "Fuite détectée entre train et test !"
    assert val_paths.isdisjoint(test_paths), "Fuite détectée entre val et test !"

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def evaluate_model_on_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
) -> dict[str, Any]:
    """Évalue un modèle sur un DataLoader et calcule toutes les métriques détaillées."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    acc = float(accuracy_score(all_labels, all_preds))
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(all_labels, all_preds, average="weighted", zero_division=0))
    macro_prec = float(precision_score(all_labels, all_preds, average="macro", zero_division=0))
    macro_rec = float(recall_score(all_labels, all_preds, average="macro", zero_division=0))
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
    report = classification_report(
        all_labels,
        all_preds,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "loss": round(avg_loss, 4),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "critical_recall": round(float(report["defaut_critique"]["recall"]), 4),
        "critical_precision": round(float(report["defaut_critique"]["precision"]), 4),
        "critical_f1": round(float(report["defaut_critique"]["f1-score"]), 4),
        "confusion_matrix": cm.tolist(),
        "per_class_report": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 4),
                "recall": round(float(report[cls]["recall"]), 4),
                "f1_score": round(float(report[cls]["f1-score"]), 4),
                "support": int(report[cls]["support"]),
            }
            for cls in class_names
        },
        "y_true": all_labels,
        "y_pred": all_preds,
    }


def benchmark_cpu_inference_ms(
    model: nn.Module,
    test_dataset: Dataset,
    max_samples: int = 100,
) -> float:
    """
    Mesure le temps d'inférence moyen sur CPU pour une image unitaire (en ms),
    reflétant les conditions réelles d'exécution de l'API FastAPI.
    """
    cpu_model = model.to("cpu")
    cpu_model.eval()
    n_samples = min(len(test_dataset), max_samples)

    with torch.no_grad():
        # Warm-up
        sample_img, _ = test_dataset[0]
        sample_batch = sample_img.unsqueeze(0)
        for _ in range(5):
            _ = cpu_model(sample_batch)

        timings: list[float] = []
        for i in range(n_samples):
            img_t, _ = test_dataset[i]
            inp = img_t.unsqueeze(0)
            t0 = time.perf_counter()
            _ = cpu_model(inp)
            t1 = time.perf_counter()
            timings.append((t1 - t0) * 1000.0)

    return round(float(np.mean(timings)), 2)


def train_baseline_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    class_names: list[str],
    epochs: int = 16,
) -> tuple[nn.Module, dict[str, list[float]], dict[str, Any]]:
    """Entraîne le modèle de référence (BaselineCNN) sans pondération ni Transfer Learning."""
    print("\n" + "=" * 70)
    print("ENTRAÎNEMENT DU MODÈLE DE RÉFÉRENCE : BaselineCNN (from scratch)")
    print("=" * 70)

    model = build_model("baseline_cnn", num_classes=len(class_names), dropout=0.35).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
    }
    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            run_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_loss = run_loss / total
        train_acc = correct / total
        val_res = evaluate_model_on_loader(model, val_loader, criterion, device, class_names)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(val_res["loss"])
        history["train_acc"].append(round(train_acc, 4))
        history["val_acc"].append(val_res["accuracy"])
        history["val_macro_f1"].append(val_res["macro_f1"])

        score = val_res["macro_f1"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"[Baseline] Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.3f} | "
            f"val_loss={val_res['loss']:.4f} acc={val_res['accuracy']:.3f} "
            f"macro_f1={val_res['macro_f1']:.3f} crit_rec={val_res['critical_recall']:.3f}"
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)
    meta = {"best_epoch": best_epoch, "best_val_macro_f1": best_score, "epochs_trained": epochs}
    return model, history, meta


def train_improved_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights_tensor: torch.Tensor,
    device: torch.device,
    class_names: list[str],
    warmup_epochs: int = 4,
    finetune_epochs: int = 20,
) -> tuple[nn.Module, dict[str, list[float]], dict[str, Any]]:
    """
    Entraîne le modèle amélioré (ResNet-18 pré-entraîné ImageNet) en deux phases :
    1) Warm-up de la tête de classification (backbone gelé).
    2) Fine-tuning complet avec taux d'apprentissage différentiels, CosineAnnealingLR,
       perte pondérée pour le déséquilibre de classes et early stopping sur Macro-F1.
    """
    print("\n" + "=" * 70)
    print("ENTRAÎNEMENT DU MODÈLE AMÉLIORÉ : ResNet-18 (Transfer Learning + Fine-Tuning)")
    print("=" * 70)

    model = build_model(
        "resnet18_improved",
        num_classes=len(class_names),
        pretrained=True,
        dropout=0.4,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights_tensor.to(device),
        label_smoothing=0.03,
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
    }
    best_tuple = (-1.0, -1.0, -999.0)  # (val_macro_f1, val_critical_recall, -val_loss)
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    # Phase 1 : gel du backbone, entraînement de la tête
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("fc.")

    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
    total_epochs = warmup_epochs + finetune_epochs

    for epoch in range(1, warmup_epochs + 1):
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            run_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        train_loss = run_loss / total
        train_acc = correct / total
        val_res = evaluate_model_on_loader(model, val_loader, criterion, device, class_names)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(val_res["loss"])
        history["train_acc"].append(round(train_acc, 4))
        history["val_acc"].append(val_res["accuracy"])
        history["val_macro_f1"].append(val_res["macro_f1"])

        score_tuple = (val_res["macro_f1"], val_res["critical_recall"], -val_res["loss"])
        if score_tuple > best_tuple:
            best_tuple = score_tuple
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"[ResNet18-Warmup] Epoch {epoch:02d}/{total_epochs:02d} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.3f} | "
            f"val_loss={val_res['loss']:.4f} acc={val_res['accuracy']:.3f} "
            f"macro_f1={val_res['macro_f1']:.3f} crit_rec={val_res['critical_recall']:.3f}"
        )

    # Phase 2 : dégel complet avec LR différentiel + CosineAnnealingLR + Early Stopping
    for param in model.parameters():
        param.requires_grad = True

    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    head_params = list(model.fc.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1.5e-4},
            {"params": head_params, "lr": 5e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=finetune_epochs, eta_min=1e-6)

    patience = 8
    epochs_no_improve = 0

    for ft_step in range(1, finetune_epochs + 1):
        epoch = warmup_epochs + ft_step
        model.train()
        run_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            run_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

        scheduler.step()
        train_loss = run_loss / total
        train_acc = correct / total
        val_res = evaluate_model_on_loader(model, val_loader, criterion, device, class_names)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(val_res["loss"])
        history["train_acc"].append(round(train_acc, 4))
        history["val_acc"].append(val_res["accuracy"])
        history["val_macro_f1"].append(val_res["macro_f1"])

        score_tuple = (val_res["macro_f1"], val_res["critical_recall"], -val_res["loss"])
        if score_tuple > best_tuple:
            best_tuple = score_tuple
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        print(
            f"[ResNet18-FineTune] Epoch {epoch:02d}/{total_epochs:02d} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.3f} | "
            f"val_loss={val_res['loss']:.4f} acc={val_res['accuracy']:.3f} "
            f"macro_f1={val_res['macro_f1']:.3f} crit_rec={val_res['critical_recall']:.3f}"
        )

        if epochs_no_improve >= patience:
            print(f"[ResNet18] Early stopping déclenché à l'époque {epoch} (meilleure : {best_epoch}).")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)
    meta = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_tuple[0],
        "epochs_trained": len(history["train_loss"]),
    }
    return model, history, meta


def plot_confusion_matrices(
    baseline_cm: np.ndarray,
    improved_cm: np.ndarray,
    display_labels: list[str],
    output_path: Path,
) -> None:
    """Génère une figure comparative claire des matrices de confusion (Baseline vs Amélioré)."""
    plt.rcParams.update({"font.size": 10, "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=200)

    configs = [
        ("Modèle de référence : BaselineCNN", baseline_cm, axes[0], "Blues"),
        ("Modèle amélioré : ResNet-18 (Fine-Tuned)", improved_cm, axes[1], "YlGnBu"),
    ]

    for title, cm, ax, cmap in configs:
        row_sums = cm.sum(axis=1, keepdims=True)
        norm_cm = np.divide(cm.astype(float), np.maximum(row_sums, 1))
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{cm[i, j]}\n({norm_cm[i, j] * 100:.1f}%)"

        sns.heatmap(
            norm_cm,
            annot=annot,
            fmt="",
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            square=True,
            linewidths=0.8,
            linecolor="#e2e8f0",
            xticklabels=display_labels,
            yticklabels=display_labels,
            ax=ax,
            annot_kws={"size": 10, "weight": "bold"},
        )
        ax.set_title(title, fontsize=12, fontweight="bold", color="#0f172a", pad=12)
        ax.set_xlabel("Classe prédite", fontsize=10.5, fontweight="bold", color="#1e293b")
        ax.set_ylabel("Classe réelle", fontsize=10.5, fontweight="bold", color="#1e293b")
        ax.tick_params(axis="x", rotation=15)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle(
        "Matrices de confusion sur le jeu de test (comptes et rappels par classe)",
        fontsize=14,
        fontweight="bold",
        color="#0b2545",
        y=1.02,
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_training_curves(
    baseline_hist: dict[str, list[float]],
    improved_hist: dict[str, list[float]],
    warmup_epochs: int,
    output_path: Path,
) -> None:
    """Génère les courbes d'apprentissage (perte et Macro-F1 / accuracy) des deux modèles."""
    plt.rcParams.update({"font.size": 10, "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=200)

    ep_base = range(1, len(baseline_hist["train_loss"]) + 1)
    ep_imp = range(1, len(improved_hist["train_loss"]) + 1)

    # Courbe 1 : Pertes entraînement & validation
    axes[0].plot(ep_base, baseline_hist["train_loss"], "--", color="#94a3b8", label="BaselineCNN - Train Loss")
    axes[0].plot(ep_base, baseline_hist["val_loss"], "-", color="#64748b", linewidth=2, label="BaselineCNN - Val Loss")
    axes[0].plot(ep_imp, improved_hist["train_loss"], "--", color="#3b82f6", label="ResNet-18 - Train Loss")
    axes[0].plot(ep_imp, improved_hist["val_loss"], "-", color="#1d4ed8", linewidth=2.3, label="ResNet-18 - Val Loss")
    axes[0].axvline(warmup_epochs + 0.5, color="#0ea5e9", linestyle=":", linewidth=1.4, label="Début fine-tuning ResNet-18")
    axes[0].set_title("Évolution de la fonction de perte (Loss)", fontsize=12, fontweight="bold", color="#0f172a")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5)

    # Courbe 2 : Validation Macro-F1 & Accuracy
    axes[1].plot(ep_base, baseline_hist["val_acc"], "--", color="#64748b", label="BaselineCNN - Val Accuracy")
    axes[1].plot(ep_base, baseline_hist["val_macro_f1"], "-", color="#475569", linewidth=2, label="BaselineCNN - Val Macro-F1")
    axes[1].plot(ep_imp, improved_hist["val_acc"], "--", color="#38bdf8", label="ResNet-18 - Val Accuracy")
    axes[1].plot(ep_imp, improved_hist["val_macro_f1"], "-", color="#0284c7", linewidth=2.4, label="ResNet-18 - Val Macro-F1")
    axes[1].axvline(warmup_epochs + 0.5, color="#0ea5e9", linestyle=":", linewidth=1.4, label="Début fine-tuning ResNet-18")
    axes[1].set_title("Performance en validation (Accuracy & Macro-F1)", fontsize=12, fontweight="bold", color="#0f172a")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.5)

    fig.suptitle(
        "Comparaison des dynamiques d'apprentissage : BaselineCNN vs ResNet-18 amélioré",
        fontsize=13.5,
        fontweight="bold",
        color="#0b2545",
        y=1.02,
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_dataset_distribution(
    stats: dict[str, Any],
    output_path: Path,
) -> None:
    """Génère un graphique de distribution des dossiers bruts vers les 3 classes cibles."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=180)

    raw_counts = stats["raw_folder_counts"]
    raw_names = list(raw_counts.keys())
    raw_vals = list(raw_counts.values())
    raw_colors = ["#0284c7" if k == "MT_Free" else "#f59e0b" if k in {"MT_Blowhole", "MT_Fray", "MT_Uneven"} else "#dc2626" for k in raw_names]

    bars1 = axes[0].barh(raw_names, raw_vals, color=raw_colors)
    axes[0].invert_yaxis()
    axes[0].set_title("Dossiers bruts du dataset (1 344 images JPG)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Nombre d'images")
    axes[0].grid(axis="x", alpha=0.25)
    for b in bars1:
        axes[0].text(b.get_width() + 12, b.get_y() + b.get_height() / 2, f"{int(b.get_width())}", va="center", fontsize=9.5, fontweight="bold")
    axes[0].set_xlim(0, max(raw_vals) * 1.16)

    target_counts = stats["target_class_counts"]
    tgt_labels = ["État normal\n(MT_Free)", "Défaut superficiel\n(Blowhole/Fray/Uneven)", "Défaut critique\n(Crack/Break)"]
    tgt_vals = [
        target_counts["etat_normal"],
        target_counts["defaut_superficiel"],
        target_counts["defaut_critique"],
    ]
    tgt_colors = ["#0284c7", "#f59e0b", "#dc2626"]
    bars2 = axes[1].bar(tgt_labels, tgt_vals, color=tgt_colors, width=0.55)
    axes[1].set_title("Regroupement en 3 classes industrielles", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("Nombre d'images")
    axes[1].grid(axis="y", alpha=0.25)
    total = sum(tgt_vals)
    for b in bars2:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 18, f"{int(h)}\n({h / total * 100:.1f}%)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].set_ylim(0, max(tgt_vals) * 1.18)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def export_test_samples(test_df: pd.DataFrame, samples_dir: Path) -> list[dict[str, str]]:
    """
    Extrait des images réelles issues du jeu de test (jamais vues en entraînement)
    et les copie dans samples/ (exemple_1.jpg, exemple_2.jpg, exemple_3.jpg).
    """
    samples_dir.mkdir(parents=True, exist_ok=True)
    exported: list[dict[str, str]] = []

    picks = [
        ("exemple_1.jpg", "defaut_critique"),
        ("exemple_2.jpg", "etat_normal"),
        ("exemple_3.jpg", "defaut_superficiel"),
    ]
    for target_filename, target_cls in picks:
        subset = test_df[test_df["target_class"] == target_cls]
        if subset.empty:
            continue
        row = subset.iloc[0]
        dest = samples_dir / target_filename
        shutil.copy2(row["filepath"], dest)
        exported.append(
            {
                "sample_file": f"samples/{target_filename}",
                "original_filename": str(row["filename"]),
                "raw_category": str(row["raw_category"]),
                "target_class": target_cls,
            }
        )
    return exported


def save_checkpoint(
    model: nn.Module,
    output_path: Path,
    arch_name: str,
    mapping_cfg: dict[str, Any],
    test_metrics: dict[str, Any],
    inference_ms: float,
    dropout: float,
    train_meta: dict[str, Any],
) -> None:
    """Sauvegarde un checkpoint autonome rechargeable sans code du notebook."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "architecture": arch_name,
        "framework": "PyTorch",
        "num_classes": len(mapping_cfg["class_names"]),
        "class_names": mapping_cfg["class_names"],
        "display_names": mapping_cfg["display_names"],
        "input_size": list(INPUT_SIZE),
        "normalization_mean": IMAGENET_MEAN,
        "normalization_std": IMAGENET_STD,
        "dropout": dropout,
        "test_metrics": {k: v for k, v in test_metrics.items() if k not in {"y_true", "y_pred"}},
        "inference_time_ms_cpu": inference_ms,
        "training_meta": train_meta,
        "model_state_dict": cpu_state,
    }
    torch.save(payload, output_path)
    print(f"[SAVE] Modèle sauvegardé : {output_path} ({output_path.stat().st_size / (1024 * 1024):.2f} Mo)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraînement Baseline vs ResNet-18 (Magnetic Tile Defects)")
    parser.add_argument("--data-dir", type=str, default=None, help="Chemin local optionnel vers le dataset")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--baseline-epochs", type=int, default=16)
    parser.add_argument("--warmup-epochs", type=int, default=4)
    parser.add_argument("--finetune-epochs", type=int, default=20)
    args = parser.parse_args()

    set_global_seed(SEED)
    device = get_training_device()
    print(f"[ENV] PyTorch {torch.__version__} | Device d'entraînement : {device}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    mapping_cfg = load_class_mapping()
    class_names: list[str] = mapping_cfg["class_names"]
    display_labels = [mapping_cfg["display_names"][c] for c in class_names]

    dataset_root = resolve_dataset_dir(args.data_dir)
    df, dataset_stats = discover_dataset_samples(dataset_root, mapping_cfg)
    print(f"[DATA] Images retenues : {dataset_stats['total_images_used']} | Masques PNG exclus : {dataset_stats['excluded_png_masks']}")
    print(f"[DATA] Répartition 3 classes : {dataset_stats['target_class_counts']}")

    train_df, val_df, test_df = make_stratified_splits(df, seed=SEED)
    print(f"[SPLIT] Train={len(train_df)} | Val={len(val_df)} | Test={len(test_df)} (seed={SEED})")

    # Calcul des poids de classes sur le jeu d'entraînement uniquement (zéro fuite)
    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(len(class_names)),
        y=train_df["label"].to_numpy(),
    )
    class_weights_tensor = torch.tensor(raw_weights, dtype=torch.float32)
    print(f"[BALANCE] Poids de classes (train) : {dict(zip(class_names, [round(float(w), 3) for w in raw_weights]))}")

    train_ds = MagneticTileDataset(train_df, transform=get_train_transform(INPUT_SIZE))
    val_ds = MagneticTileDataset(val_df, transform=get_eval_transform(INPUT_SIZE))
    test_ds = MagneticTileDataset(test_df, transform=get_eval_transform(INPUT_SIZE))

    # num_workers=0 garantit une compatibilité sans erreur sur macOS arm64 / multiprocessing
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 1. Entraînement & évaluation du BaselineCNN
    baseline_model, baseline_hist, baseline_meta = train_baseline_model(
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        class_names=class_names,
        epochs=args.baseline_epochs,
    )
    baseline_test = evaluate_model_on_loader(
        baseline_model, test_loader, nn.CrossEntropyLoss(), device, class_names
    )
    baseline_cpu_ms = benchmark_cpu_inference_ms(baseline_model, test_ds)

    # 2. Entraînement & évaluation du ResNet-18 amélioré
    improved_model, improved_hist, improved_meta = train_improved_model(
        train_loader=train_loader,
        val_loader=val_loader,
        class_weights_tensor=class_weights_tensor,
        device=device,
        class_names=class_names,
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
    )
    improved_criterion = nn.CrossEntropyLoss(weight=class_weights_tensor.to(device))
    improved_test = evaluate_model_on_loader(
        improved_model, test_loader, improved_criterion, device, class_names
    )
    improved_cpu_ms = benchmark_cpu_inference_ms(improved_model, test_ds)

    # 3. Sauvegarde des checkpoints
    save_checkpoint(
        model=baseline_model,
        output_path=MODELS_DIR / "baseline_model.pth",
        arch_name="baseline_cnn",
        mapping_cfg=mapping_cfg,
        test_metrics=baseline_test,
        inference_ms=baseline_cpu_ms,
        dropout=0.35,
        train_meta=baseline_meta,
    )
    save_checkpoint(
        model=improved_model,
        output_path=MODELS_DIR / "best_model.pth",
        arch_name="resnet18_improved",
        mapping_cfg=mapping_cfg,
        test_metrics=improved_test,
        inference_ms=improved_cpu_ms,
        dropout=0.4,
        train_meta=improved_meta,
    )

    # 4. Export comparison.csv
    comparison_rows = [
        {
            "modele": "BaselineCNN (from scratch)",
            "architecture": "CNN 3 blocs (32-64-128)",
            "accuracy": baseline_test["accuracy"],
            "macro_f1": baseline_test["macro_f1"],
            "macro_precision": baseline_test["macro_precision"],
            "macro_recall": baseline_test["macro_recall"],
            "rappel_defaut_critique": baseline_test["critical_recall"],
            "f1_defaut_critique": baseline_test["critical_f1"],
            "temps_inference_ms_cpu": baseline_cpu_ms,
        },
        {
            "modele": "ResNet-18 amélioré (Transfer Learning)",
            "architecture": "ResNet-18 ImageNet + tête Dropout + pondération",
            "accuracy": improved_test["accuracy"],
            "macro_f1": improved_test["macro_f1"],
            "macro_precision": improved_test["macro_precision"],
            "macro_recall": improved_test["macro_recall"],
            "rappel_defaut_critique": improved_test["critical_recall"],
            "f1_defaut_critique": improved_test["critical_f1"],
            "temps_inference_ms_cpu": improved_cpu_ms,
        },
    ]
    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(RESULTS_DIR / "comparison.csv", index=False, encoding="utf-8")
    print("\n[TABLEAU COMPARATIF TEST]")
    print(comp_df.to_string(index=False))

    # 5. Génération des graphiques
    plot_confusion_matrices(
        baseline_cm=np.array(baseline_test["confusion_matrix"]),
        improved_cm=np.array(improved_test["confusion_matrix"]),
        display_labels=display_labels,
        output_path=RESULTS_DIR / "confusion_matrix.png",
    )
    plot_training_curves(
        baseline_hist=baseline_hist,
        improved_hist=improved_hist,
        warmup_epochs=args.warmup_epochs,
        output_path=RESULTS_DIR / "training_curves.png",
    )
    plot_dataset_distribution(
        stats=dataset_stats,
        output_path=ASSETS_DIR / "dataset_distribution.png",
    )

    # 6. Extraction d'échantillons réels du jeu de test
    exported_samples = export_test_samples(test_df, SAMPLES_DIR)

    # 7. Export complet models/metrics.json
    metrics_payload = {
        "project": "Projet 3 : Classification d'anomalies industrielles",
        "team": "Imane Mekkaoui, Yazid Essoktani, Ahmed Douyry",
        "seed": SEED,
        "framework": "PyTorch",
        "pytorch_version": torch.__version__,
        "training_device": str(device),
        "best_model_file": "models/best_model.pth",
        "baseline_model_file": "models/baseline_model.pth",
        "active_architecture": "resnet18_improved",
        "active_architecture_label": "ResNet-18 pré-entraîné ImageNet (Transfer Learning + Fine-Tuning + régularisation Dropout/Weight Decay)",
        "preprocessing": get_preprocessing_spec(),
        "dataset": {
            **dataset_stats,
            "split_sizes": {
                "train": int(len(train_df)),
                "val": int(len(val_df)),
                "test": int(len(test_df)),
            },
            "split_class_counts": {
                "train": {c: int((train_df["target_class"] == c).sum()) for c in class_names},
                "val": {c: int((val_df["target_class"] == c).sum()) for c in class_names},
                "test": {c: int((test_df["target_class"] == c).sum()) for c in class_names},
            },
            "class_weights_train": {
                c: round(float(w), 4) for c, w in zip(class_names, raw_weights)
            },
        },
        "models": {
            "baseline_cnn": {
                "architecture_label": "BaselineCNN (3 blocs Conv2d-BatchNorm-ReLU-MaxPool + MLP)",
                "training_meta": baseline_meta,
                "inference_time_ms_cpu": baseline_cpu_ms,
                "test_metrics": {k: v for k, v in baseline_test.items() if k not in {"y_true", "y_pred"}},
            },
            "resnet18_improved": {
                "architecture_label": "ResNet-18 pré-entraîné ImageNet + tête Dropout(0.4/0.3) + Loss pondérée",
                "training_meta": improved_meta,
                "inference_time_ms_cpu": improved_cpu_ms,
                "test_metrics": {k: v for k, v in improved_test.items() if k not in {"y_true", "y_pred"}},
            },
        },
        "exported_test_samples": exported_samples,
        "limitations": [
            "Risque de faux négatif critique : même avec un rappel élevé sur 'defaut_critique', une micro-fissure peu contrastée peut être classée en 'defaut_superficiel' ou 'etat_normal'. Toute pièce classée normale avec confiance modérée doit faire l'objet d'un contrôle humain.",
            "Déséquilibre initial du dataset : 'etat_normal' représente 70,8 % (952/1 344) contre 10,6 % (142/1 344) pour 'defaut_critique', limitant la diversité visuelle des fissures/cassures (57 Crack, 85 Break).",
            "Spécificité de domaine : images en niveaux de gris de tuiles magnétiques acquises sous éclairage contrôlé ; un changement de matériau, d'angle ou de luminosité dégrade la généralisation.",
            "Redimensionnement à 224x224 : les défauts très fins (micro-fissures) peuvent perdre en netteté lors du rééchantillonnage depuis des résolutions rectangulaires allongées.",
            "Outil d'aide à la décision par IA : ce prototype académique ne remplace pas la validation réglementaire d'un inspecteur qualité certifié.",
        ],
    }

    with (MODELS_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    print("\n[OK] Entraînement, évaluation et export des artefacts terminés avec succès !")


if __name__ == "__main__":
    main()

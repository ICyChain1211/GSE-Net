"""Training and strict held-out evaluation for GSE-Net."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from .constants import CLASS_NAMES, GIIRS_COLUMNS, TAB_FEATURES
from .data import (
    ArrayDataset,
    NormalizationStats,
    load_test_after_selection,
    prepare_training_and_validation,
    strict_split,
    validate_fold_directory,
)
from .model import GSENet, ModelConfig


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 1211
    batch_size: int = 2048
    learning_rate: float = 1e-4
    weight_decay: float = 3e-4
    epochs: int = 2000
    patience: int = 50
    class_weight_alpha: float = 0.1
    num_workers: int = 2
    gradient_clip: float = 1.0


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    value = requested.strip().lower()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("A CUDA device was requested, but CUDA is unavailable.")
    return device


def compute_class_weights(labels: np.ndarray, alpha: float) -> torch.Tensor:
    if alpha < 0:
        raise ValueError("class_weight_alpha must be non-negative.")
    counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Every class must occur in the training folds: {counts.tolist()}")
    frequencies = counts / counts.sum()
    weights = np.power(1.0 / frequencies, alpha)
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def _autocast_context(device: torch.device):
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    return torch.autocast(
        device_type=device.type,
        enabled=device.type == "cuda",
        dtype=dtype,
    )


def _grad_scaler(device: torch.device):
    enabled = device.type == "cuda"
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(
    model: GSENet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    class_weights: torch.Tensor,
    device: torch.device,
    gradient_clip: float,
) -> float:
    model.train()
    total_loss = 0.0
    total_rows = 0
    for giirs, tabular, labels in loader:
        giirs = giirs.to(device, non_blocking=True)
        tabular = tabular.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device):
            logits = model(giirs, tabular)
            batch, ensemble, classes = logits.shape
            loss = F.cross_entropy(
                logits.reshape(batch * ensemble, classes),
                labels.repeat_interleave(ensemble),
                weight=class_weights,
            )
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
        total_loss += float(loss.item()) * int(labels.shape[0])
        total_rows += int(labels.shape[0])
    return total_loss / max(total_rows, 1)


@torch.no_grad()
def predict(
    model: GSENet, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    labels_parts: list[np.ndarray] = []
    probability_parts: list[np.ndarray] = []
    for giirs, tabular, labels in loader:
        giirs = giirs.to(device, non_blocking=True)
        tabular = tabular.to(device, non_blocking=True)
        with _autocast_context(device):
            logits = model(giirs, tabular)
        probabilities = torch.softmax(logits.float(), dim=-1).mean(dim=1)
        probabilities /= probabilities.sum(dim=1, keepdim=True).clamp_min(1e-8)
        labels_parts.append(labels.numpy())
        probability_parts.append(probabilities.cpu().numpy())
    y_true = np.concatenate(labels_parts).astype(np.int64, copy=False)
    y_probability = np.concatenate(probability_parts).astype(np.float32, copy=False)
    y_pred = y_probability.argmax(axis=1).astype(np.int64, copy=False)
    return y_true, y_pred, y_probability


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, Any]:
    labels = list(range(len(CLASS_NAMES)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "f1_per_class": f1_score(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
        .astype(float)
        .tolist(),
        "precision_per_class": precision_score(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
        .astype(float)
        .tolist(),
        "recall_per_class": recall_score(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
        .astype(float)
        .tolist(),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels
        ).astype(int).tolist(),
    }


def _loader(
    dataset: ArrayDataset,
    config: TrainingConfig,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=config.num_workers > 0,
    )


def _checkpoint_payload(
    model: GSENet,
    model_config: ModelConfig,
    training_config: TrainingConfig,
    normalization: NormalizationStats,
    split_metadata: dict[str, Any],
    best_epoch: int,
    best_validation_f1: float,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "model_state_dict": {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        },
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "normalization": normalization.to_checkpoint(),
        "features": {
            "giirs": list(GIIRS_COLUMNS),
            "tabular": list(TAB_FEATURES),
            "classes": list(CLASS_NAMES),
        },
        "split": split_metadata,
        "selection": {
            "criterion": "validation_macro_f1",
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_validation_f1,
        },
    }


def _load_selected_model(
    checkpoint_path: Path, device: torch.device
) -> tuple[GSENet, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = GSENet(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    return model, checkpoint


def run_strict_training(
    data_dir: Path,
    output_dir: Path,
    test_fold: int,
    training_config: TrainingConfig,
    model_config: ModelConfig,
    requested_device: str = "auto",
) -> dict[str, Any]:
    validate_fold_directory(data_dir)
    split = strict_split(test_fold)
    fold_output = output_dir / f"fold{test_fold}"
    if fold_output.exists() and any(fold_output.iterdir()):
        raise FileExistsError(
            f"Output for fold{test_fold} already exists and is not empty."
        )
    fold_output.mkdir(parents=True, exist_ok=True)

    _set_seed(training_config.seed)
    device = select_device(requested_device)
    prepared = prepare_training_and_validation(data_dir, split)
    train_dataset = ArrayDataset(
        prepared.train_giirs, prepared.train_tabular, prepared.train_labels
    )
    validation_dataset = ArrayDataset(
        prepared.validation_giirs,
        prepared.validation_tabular,
        prepared.validation_labels,
    )
    train_loader = _loader(train_dataset, training_config, True, device)
    validation_loader = _loader(
        validation_dataset, training_config, False, device
    )

    model = GSENet(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=10, min_lr=1e-6
    )
    scaler = _grad_scaler(device)
    class_weights = compute_class_weights(
        prepared.train_labels, training_config.class_weight_alpha
    ).to(device)

    checkpoint_path = fold_output / "best_model.pt"
    best_validation_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    split_metadata = split.as_filenames()

    for epoch in range(1, training_config.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            class_weights,
            device,
            training_config.gradient_clip,
        )
        validation_true, validation_pred, _ = predict(
            model, validation_loader, device
        )
        validation_metrics = classification_metrics(
            validation_true, validation_pred
        )
        validation_f1 = float(validation_metrics["f1_macro"])
        scheduler.step(validation_f1)
        improved = validation_f1 > best_validation_f1
        if improved:
            best_validation_f1 = validation_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                _checkpoint_payload(
                    model,
                    model_config,
                    training_config,
                    prepared.normalization,
                    split_metadata,
                    best_epoch,
                    best_validation_f1,
                ),
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation": validation_metrics,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "graph_residual_scale": float(
                    model.compressor.residual_scale.detach().cpu().item()
                ),
                "selected": improved,
            }
        )
        print(
            f"[epoch] {epoch}/{training_config.epochs} "
            f"loss={train_loss:.6f} val_macro_f1={validation_f1:.6f} "
            f"best={best_validation_f1:.6f} "
            f"patience={epochs_without_improvement}/{training_config.patience}",
            flush=True,
        )
        if epochs_without_improvement >= training_config.patience:
            break

    if not checkpoint_path.is_file():
        raise RuntimeError("Training ended without a selected checkpoint.")
    (fold_output / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    selected_model, checkpoint = _load_selected_model(checkpoint_path, device)
    normalization = NormalizationStats.from_checkpoint(checkpoint["normalization"])

    # The independent test fold is first opened here, after checkpoint selection.
    test_giirs, test_tabular, test_labels, test_audit = load_test_after_selection(
        data_dir, split, normalization
    )
    test_loader = _loader(
        ArrayDataset(test_giirs, test_tabular, test_labels),
        training_config,
        False,
        device,
    )
    y_true, y_pred, y_probability = predict(selected_model, test_loader, device)
    test_metrics = classification_metrics(y_true, y_pred)
    np.savez_compressed(
        fold_output / "test_predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        probabilities=y_probability,
    )
    result = {
        "model": "GSE-Net physical-residual",
        "split": split_metadata,
        "selection": checkpoint["selection"],
        "training": asdict(training_config),
        "data_audit": {
            **prepared.audit,
            "test": test_audit,
            "test_rows": int(len(test_labels)),
        },
        "test": test_metrics,
        "artifacts": {
            "checkpoint": "best_model.pt",
            "history": "history.json",
            "predictions": "test_predictions.npz",
        },
    }
    (fold_output / "metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(
        f"[complete] fold={test_fold} best_epoch={best_epoch} "
        f"test_accuracy={test_metrics['accuracy']:.6f} "
        f"test_macro_f1={test_metrics['f1_macro']:.6f}",
        flush=True,
    )
    return result


__all__ = [
    "TrainingConfig",
    "classification_metrics",
    "compute_class_weights",
    "run_strict_training",
    "select_device",
]

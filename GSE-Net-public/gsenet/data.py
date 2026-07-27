"""Read pre-built Feather folds for strict GSE-Net evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.feather as feather
import torch
from torch.utils.data import Dataset

from .constants import (
    BTD_FEATURES,
    GIIRS_COLUMNS,
    LABEL_COLUMN,
    LABEL_TO_INDEX,
    RAW_TAB_FEATURES,
    REQUIRED_COLUMNS,
    TAB_FEATURES,
)


@dataclass(frozen=True)
class SplitDefinition:
    test_fold: int
    validation_fold: int
    training_folds: tuple[int, ...]

    def as_filenames(self) -> dict[str, Any]:
        return {
            "training": [fold_filename(fold) for fold in self.training_folds],
            "validation": fold_filename(self.validation_fold),
            "test": fold_filename(self.test_fold),
            "protocol": "strict_3train_1validation_1test",
            "test_loaded_after_model_selection": True,
        }


@dataclass
class RawFold:
    giirs: np.ndarray
    tabular: np.ndarray
    labels: np.ndarray
    audit: dict[str, Any]


@dataclass
class NormalizationStats:
    giirs_mean: np.ndarray
    giirs_std: np.ndarray
    tabular_mean: np.ndarray
    tabular_std: np.ndarray

    def to_checkpoint(self) -> dict[str, torch.Tensor]:
        return {
            "giirs_mean": torch.from_numpy(self.giirs_mean.copy()),
            "giirs_std": torch.from_numpy(self.giirs_std.copy()),
            "tabular_mean": torch.from_numpy(self.tabular_mean.copy()),
            "tabular_std": torch.from_numpy(self.tabular_std.copy()),
        }

    @classmethod
    def from_checkpoint(cls, values: dict[str, torch.Tensor]) -> "NormalizationStats":
        return cls(
            giirs_mean=values["giirs_mean"].cpu().numpy().astype(np.float32),
            giirs_std=values["giirs_std"].cpu().numpy().astype(np.float32),
            tabular_mean=values["tabular_mean"].cpu().numpy().astype(np.float32),
            tabular_std=values["tabular_std"].cpu().numpy().astype(np.float32),
        )


@dataclass
class PreparedData:
    train_giirs: np.ndarray
    train_tabular: np.ndarray
    train_labels: np.ndarray
    validation_giirs: np.ndarray
    validation_tabular: np.ndarray
    validation_labels: np.ndarray
    normalization: NormalizationStats
    audit: dict[str, Any]


class ArrayDataset(Dataset):
    def __init__(
        self, giirs: np.ndarray, tabular: np.ndarray, labels: np.ndarray
    ) -> None:
        if not (len(giirs) == len(tabular) == len(labels)):
            raise ValueError("Feature and label arrays have inconsistent lengths.")
        self.giirs = np.asarray(giirs, dtype=np.float32)
        self.tabular = np.asarray(tabular, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, np.int64]:
        return self.giirs[index], self.tabular[index], self.labels[index]


def fold_filename(fold: int) -> str:
    if fold not in range(1, 6):
        raise ValueError(f"Fold must be in 1..5, got {fold}.")
    return f"fold{fold}.feather"


def strict_split(test_fold: int) -> SplitDefinition:
    if test_fold not in range(1, 6):
        raise ValueError(f"test_fold must be in 1..5, got {test_fold}.")
    validation_fold = test_fold % 5 + 1
    training_folds = tuple(
        fold
        for fold in range(1, 6)
        if fold not in (test_fold, validation_fold)
    )
    return SplitDefinition(test_fold, validation_fold, training_folds)


def validate_fold_directory(data_dir: Path) -> None:
    if not data_dir.is_dir():
        raise FileNotFoundError("The requested data directory does not exist.")
    expected = {fold_filename(fold) for fold in range(1, 6)}
    existing = {path.name for path in data_dir.glob("*.feather")}
    missing = sorted(expected - existing)
    unexpected = sorted(existing - expected)
    if missing:
        raise FileNotFoundError(f"Missing required fold files: {missing}")
    if unexpected:
        raise ValueError(f"Unexpected Feather files in data directory: {unexpected}")
    empty = sorted(
        filename
        for filename in expected
        if (data_dir / filename).stat().st_size == 0
    )
    if empty:
        raise ValueError(f"Empty fold files: {empty}")


def _column_stack(table: Any, columns: tuple[str, ...]) -> np.ndarray:
    return np.column_stack(
        [
            table[column].combine_chunks().to_numpy(zero_copy_only=False)
            for column in columns
        ]
    ).astype(np.float32, copy=False)


def read_fold(data_dir: Path, fold: int) -> RawFold:
    filename = fold_filename(fold)
    path = data_dir / filename
    table = feather.read_table(path, columns=list(REQUIRED_COLUMNS), memory_map=True)
    missing = sorted(set(REQUIRED_COLUMNS) - set(table.column_names))
    if missing:
        raise ValueError(f"{filename} is missing required columns: {missing}")

    giirs = _column_stack(table, GIIRS_COLUMNS)
    tabular = _column_stack(table, RAW_TAB_FEATURES)
    raw_labels = (
        table[LABEL_COLUMN].combine_chunks().to_numpy(zero_copy_only=False)
    )
    raw_labels = np.asarray(raw_labels)
    label_finite = np.isfinite(raw_labels)
    integer_labels = np.zeros(len(raw_labels), dtype=np.int64)
    integer_labels[label_finite] = raw_labels[label_finite].astype(np.int64)
    valid_labels = label_finite & np.isin(
        integer_labels, tuple(LABEL_TO_INDEX)
    )
    if np.issubdtype(raw_labels.dtype, np.floating):
        valid_labels &= raw_labels == integer_labels

    finite_features = np.isfinite(giirs).all(axis=1) & np.isfinite(tabular).all(
        axis=1
    )
    keep = valid_labels & finite_features
    labels = np.asarray(
        [LABEL_TO_INDEX[int(value)] for value in integer_labels[keep]],
        dtype=np.int64,
    )
    audit = {
        "file": filename,
        "rows_total": int(len(raw_labels)),
        "rows_kept": int(keep.sum()),
        "rows_removed": int((~keep).sum()),
        "invalid_label_rows": int((~valid_labels).sum()),
        "nonfinite_feature_rows": int((~finite_features).sum()),
        "class_counts": np.bincount(labels, minlength=4).astype(int).tolist(),
    }
    print(
        f"[data] {filename}: kept={audit['rows_kept']} "
        f"removed={audit['rows_removed']}",
        flush=True,
    )
    return RawFold(giirs[keep], tabular[keep], labels, audit)


def add_adjacent_btds(raw_tabular: np.ndarray) -> np.ndarray:
    raw_tabular = np.asarray(raw_tabular, dtype=np.float32)
    if raw_tabular.ndim != 2 or raw_tabular.shape[1] != len(RAW_TAB_FEATURES):
        raise ValueError(
            f"Expected {len(RAW_TAB_FEATURES)} raw tabular features, "
            f"got {tuple(raw_tabular.shape)}"
        )
    brightness_temperatures = raw_tabular[:, :7]
    differences = brightness_temperatures[:, :-1] - brightness_temperatures[:, 1:]
    result = np.hstack([raw_tabular, differences.astype(np.float32, copy=False)])
    if result.shape[1] != len(TAB_FEATURES) or differences.shape[1] != len(
        BTD_FEATURES
    ):
        raise RuntimeError("Unexpected engineered tabular feature count.")
    return result.astype(np.float32, copy=False)


def _mean_and_std(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(values, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(values, axis=0, dtype=np.float64).astype(np.float32)
    return mean, np.maximum(std, np.float32(1e-6))


def _standardize(
    values: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    return (
        (np.asarray(values, dtype=np.float32) - mean) / np.maximum(std, 1e-6)
    ).astype(np.float32, copy=False)


def prepare_training_and_validation(
    data_dir: Path, split: SplitDefinition
) -> PreparedData:
    training_folds = [read_fold(data_dir, fold) for fold in split.training_folds]
    validation = read_fold(data_dir, split.validation_fold)

    train_giirs_raw = np.concatenate(
        [fold.giirs for fold in training_folds], axis=0
    ).astype(np.float32, copy=False)
    train_tabular_raw = np.concatenate(
        [fold.tabular for fold in training_folds], axis=0
    ).astype(np.float32, copy=False)
    train_labels = np.concatenate(
        [fold.labels for fold in training_folds], axis=0
    ).astype(np.int64, copy=False)

    train_tabular_engineered = add_adjacent_btds(train_tabular_raw)
    validation_tabular_engineered = add_adjacent_btds(validation.tabular)
    giirs_mean, giirs_std = _mean_and_std(train_giirs_raw)
    tabular_mean, tabular_std = _mean_and_std(train_tabular_engineered)
    normalization = NormalizationStats(
        giirs_mean=giirs_mean,
        giirs_std=giirs_std,
        tabular_mean=tabular_mean,
        tabular_std=tabular_std,
    )

    audit = {
        "training": [fold.audit for fold in training_folds],
        "validation": validation.audit,
        "training_rows": int(len(train_labels)),
        "validation_rows": int(len(validation.labels)),
        "normalization_source": [
            fold_filename(fold) for fold in split.training_folds
        ],
    }
    return PreparedData(
        train_giirs=_standardize(train_giirs_raw, giirs_mean, giirs_std),
        train_tabular=_standardize(
            train_tabular_engineered, tabular_mean, tabular_std
        ),
        train_labels=train_labels,
        validation_giirs=_standardize(
            validation.giirs, giirs_mean, giirs_std
        ),
        validation_tabular=_standardize(
            validation_tabular_engineered, tabular_mean, tabular_std
        ),
        validation_labels=validation.labels,
        normalization=normalization,
        audit=audit,
    )


def load_test_after_selection(
    data_dir: Path,
    split: SplitDefinition,
    normalization: NormalizationStats,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    test = read_fold(data_dir, split.test_fold)
    test_tabular = add_adjacent_btds(test.tabular)
    return (
        _standardize(
            test.giirs, normalization.giirs_mean, normalization.giirs_std
        ),
        _standardize(
            test_tabular,
            normalization.tabular_mean,
            normalization.tabular_std,
        ),
        test.labels,
        test.audit,
    )


__all__ = [
    "ArrayDataset",
    "NormalizationStats",
    "PreparedData",
    "SplitDefinition",
    "fold_filename",
    "load_test_after_selection",
    "prepare_training_and_validation",
    "strict_split",
    "validate_fold_directory",
]

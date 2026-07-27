#!/usr/bin/env python3
"""Run all five strict GSE-Net rotations and aggregate test metrics."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from gsenet.constants import CLASS_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run strict five-fold GSE-Net.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--seed", type=int, default=1211)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--class-weight-alpha", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)),
    }


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    scalar_metrics = ("accuracy", "balanced_accuracy", "f1_macro")
    summary: dict[str, Any] = {
        metric: _summary([float(result["test"][metric]) for result in results])
        for metric in scalar_metrics
    }
    summary["f1_per_class"] = {
        class_name: _summary(
            [
                float(result["test"]["f1_per_class"][class_index])
                for result in results
            ]
        )
        for class_index, class_name in enumerate(CLASS_NAMES)
    }
    return {
        "protocol": "strict_3train_1validation_1test",
        "folds": [
            {
                "test_fold": fold,
                "validation_fold": fold % 5 + 1,
                "metrics_file": f"fold{fold}/metrics.json",
            }
            for fold in range(1, 6)
        ],
        "summary": summary,
    }


def main() -> None:
    args = parse_args()
    script = Path(__file__).with_name("train.py")
    common = [
        "--data-dir",
        str(args.data_dir),
        "--output-dir",
        str(args.output_dir),
        "--device",
        args.device,
        "--seed",
        str(args.seed),
        "--batch-size",
        str(args.batch_size),
        "--learning-rate",
        str(args.learning_rate),
        "--weight-decay",
        str(args.weight_decay),
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
        "--class-weight-alpha",
        str(args.class_weight_alpha),
        "--num-workers",
        str(args.num_workers),
    ]
    for fold in range(1, 6):
        subprocess.run(
            [sys.executable, str(script), *common, "--test-fold", str(fold)],
            check=True,
        )

    results = [
        json.loads(
            (args.output_dir / f"fold{fold}" / "metrics.json").read_text(
                encoding="utf-8"
            )
        )
        for fold in range(1, 6)
    ]
    summary = aggregate(results)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "five_fold_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        "[five-fold complete] "
        f"accuracy={summary['summary']['accuracy']['mean']:.6f} "
        f"macro_f1={summary['summary']['f1_macro']['mean']:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

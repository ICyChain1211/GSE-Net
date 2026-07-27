#!/usr/bin/env python3
"""Train and evaluate one strict GSE-Net fold rotation."""

from __future__ import annotations

import argparse
from pathlib import Path

from gsenet.model import ModelConfig
from gsenet.training import TrainingConfig, run_strict_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one strict 3/1/1 GSE-Net fold rotation."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-fold", type=int, choices=range(1, 6), required=True)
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


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.epochs <= 0 or args.patience <= 0:
        raise ValueError("batch-size, epochs, and patience must be positive.")
    if args.num_workers < 0:
        raise ValueError("num-workers must be non-negative.")
    training_config = TrainingConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        patience=args.patience,
        class_weight_alpha=args.class_weight_alpha,
        num_workers=args.num_workers,
    )
    run_strict_training(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        test_fold=args.test_fold,
        training_config=training_config,
        model_config=ModelConfig(),
        requested_device=args.device,
    )


if __name__ == "__main__":
    main()

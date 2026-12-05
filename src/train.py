"""CLI entry point for Brain Tumor MRI training and evaluation."""

from __future__ import annotations

import argparse
import os
import shutil

import torch

from .engine import evaluate_test, train, try_gpu
from .models import get_model
from .preprocessing import (
    clean_dataset_to_disk,
    create_dataloaders,
    remove_duplicates,
)

KAGGLE_DATASET = "sartajbhuvaji/brain-tumor-classification-mri"


def _download_from_kaggle(dest_dir: str = "data/dataset_mri") -> str:
    import kagglehub

    raw_download = kagglehub.dataset_download(KAGGLE_DATASET)
    nested = os.path.join(raw_download, "archive_MRI")
    src_mri = nested if os.path.isdir(nested) else raw_download
    if os.path.exists(dest_dir):
        shutil.rmtree(dest_dir)
    shutil.copytree(src_mri, dest_dir)
    return dest_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a CNN for 4-class Brain Tumor MRI classification."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to raw MRI dataset folder (Training/ and Testing/). Downloads from Kaggle if omitted.",
    )
    parser.add_argument(
        "--cleaned-dir",
        type=str,
        default="data/mri_cleaned",
        help="Directory to store cleaned 224x224 MRI images.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="vgg5_flat",
        choices=["vgg5_flat", "vgg5_adaptive", "alexnet", "googlenet"],
        help="Model architecture to train.",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size.")
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable training-set data augmentation.",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="Run MD5 deduplication in-place on --data-dir before cleaning.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save model weights and evaluation plots.",
    )
    parser.add_argument("--seed", type=int, default=67, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    data_dir = args.data_dir or _download_from_kaggle()

    if args.dedup:
        removed, remaining = remove_duplicates(data_dir)
        print(f"Deduplication complete: removed {removed}, remaining {remaining} scans.")

    if not os.path.isdir(args.cleaned_dir) or not os.listdir(args.cleaned_dir):
        print(f"Cleaning raw scans from {data_dir} -> {args.cleaned_dir}...")
        clean_dataset_to_disk(data_dir, args.cleaned_dir)

    train_loader, val_loader, test_loader, class_weights, class_names = create_dataloaders(
        cleaned_dir=args.cleaned_dir,
        batch_size=args.batch_size,
        seed=args.seed,
        augment_train=not args.no_augment,
    )

    device = try_gpu()
    net = get_model(args.model, in_channels=1, num_classes=len(class_names))
    n_params = sum(p.numel() for p in net.parameters())
    print(f"Model: {args.model} ({n_params:,} parameters)")

    curve_path = os.path.join(args.output_dir, f"{args.model}_training_curve.png")
    train(
        net=net,
        train_iter=train_loader,
        val_iter=val_loader,
        num_epochs=args.epochs,
        lr=args.lr,
        class_weights=class_weights,
        device=device,
        seed=args.seed,
        plot_path=curve_path,
    )

    cm_path = os.path.join(args.output_dir, f"{args.model}_confusion_matrix.png")
    acc, macro_f1 = evaluate_test(
        net=net,
        test_iter=test_loader,
        class_names=class_names,
        title=f"MRI — {args.model} (Test Set)",
        device=device,
        save_path=cm_path,
    )

    weights_path = os.path.join(args.output_dir, f"{args.model}_mri.pth")
    torch.save(net.state_dict(), weights_path)
    print(f"Saved weights to {weights_path} | Test Acc: {acc:.4f} | Macro-F1: {macro_f1:.4f}")


if __name__ == "__main__":
    main()

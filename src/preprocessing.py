"""Data deduplication, MRI contour cleaning, splitting, and DataLoader utilities."""

from __future__ import annotations

import hashlib
import os
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils import data
from torchvision import datasets, transforms

MRI_CATEGORIES = [
    "glioma_tumor",
    "meningioma_tumor",
    "no_tumor",
    "pituitary_tumor",
]
MRI_SPLITS = ["Training", "Testing"]


def remove_duplicates(
    data_dir: str,
    categories: Iterable[str] = MRI_CATEGORIES,
    splits: Iterable[str] = MRI_SPLITS,
) -> tuple[int, int]:
    """Remove exact duplicate MRI scans via MD5 hashing across splits and classes."""
    seen_hashes: set[str] = set()
    removed = 0

    for cat in categories:
        for split in splits:
            folder_path = os.path.join(data_dir, split, cat)
            if not os.path.isdir(folder_path):
                continue
            for image in sorted(os.listdir(folder_path)):
                file_path = os.path.join(folder_path, image)
                if not os.path.isfile(file_path):
                    continue
                with open(file_path, "rb") as f:
                    image_hash = hashlib.md5(f.read()).hexdigest()
                if image_hash in seen_hashes:
                    os.remove(file_path)
                    removed += 1
                else:
                    seen_hashes.add(image_hash)

    return removed, len(seen_hashes)


def cleaning(img: Image.Image, size: tuple[int, int] = (224, 224)) -> Image.Image:
    """Isolate the brain region via autocontrast + Otsu thresholding and resize."""
    gray = ImageOps.autocontrast(img.convert("L"))
    arr = np.array(gray)

    _, thresh = cv2.threshold(arr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return gray.resize(size)

    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    box = gray.crop((x, y, x + w, y + h))
    return box.resize(size)


def clean_dataset_to_disk(
    raw_dir: str,
    cleaned_dir: str,
    size: tuple[int, int] = (224, 224),
    categories: Iterable[str] = MRI_CATEGORIES,
    splits: Iterable[str] = MRI_SPLITS,
) -> str:
    """Clean every MRI scan under raw_dir and save results to cleaned_dir."""
    for split in splits:
        for cat in categories:
            path_folder = os.path.join(raw_dir, split, cat)
            clean_folder = os.path.join(cleaned_dir, split, cat)
            os.makedirs(clean_folder, exist_ok=True)
            if not os.path.isdir(path_folder):
                continue

            for img_name in sorted(os.listdir(path_folder)):
                src_file = os.path.join(path_folder, img_name)
                if not os.path.isfile(src_file):
                    continue
                with Image.open(src_file) as img:
                    clean_img = cleaning(img, size=size)
                    clean_img.save(os.path.join(clean_folder, img_name))

    return cleaned_dir


def create_dataloaders(
    cleaned_dir: str,
    batch_size: int = 64,
    seed: int = 67,
    augment_train: bool = True,
) -> tuple[data.DataLoader, data.DataLoader, data.DataLoader, np.ndarray, list[str]]:
    """Create stratified 70/15/15 DataLoaders and balanced training class weights."""
    eval_trans = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
        ]
    )
    aug_trans = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ToTensor(),
        ]
    )

    tumor_d1 = datasets.ImageFolder(
        root=os.path.join(cleaned_dir, "Training"),
        transform=eval_trans,
    )
    tumor_d2 = datasets.ImageFolder(
        root=os.path.join(cleaned_dir, "Testing"),
        transform=eval_trans,
    )
    tumor_full_dataset = data.ConcatDataset([tumor_d1, tumor_d2])

    tumor_targets = tumor_d1.targets + tumor_d2.targets
    tumor_indices = list(range(len(tumor_full_dataset)))

    train_idx, temp_idx, train_targets, temp_targets = train_test_split(
        tumor_indices,
        tumor_targets,
        test_size=0.30,
        random_state=seed,
        stratify=tumor_targets,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=seed,
        stratify=temp_targets,
    )

    if augment_train:
        d1_aug = datasets.ImageFolder(
            root=os.path.join(cleaned_dir, "Training"),
            transform=aug_trans,
        )
        d2_aug = datasets.ImageFolder(
            root=os.path.join(cleaned_dir, "Testing"),
            transform=aug_trans,
        )
        full_aug = data.ConcatDataset([d1_aug, d2_aug])
        train_set = data.Subset(full_aug, train_idx)
    else:
        train_set = data.Subset(tumor_full_dataset, train_idx)

    val_set = data.Subset(tumor_full_dataset, val_idx)
    test_set = data.Subset(tumor_full_dataset, test_idx)

    train_loader = data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = data.DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = data.DataLoader(test_set, batch_size=batch_size, shuffle=False)

    class_names = list(tumor_d1.classes)
    class_weights = np.round(
        compute_class_weight(
            class_weight="balanced",
            classes=np.arange(len(class_names)),
            y=np.array(train_targets),
        ),
        3,
    )

    return train_loader, val_loader, test_loader, class_weights, class_names

"""Dataset and DataLoader utilities for MarsLens HiRISE v3.2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ModeType = Literal["multiclass", "binary_crater"]

IMAGE_SIZE = 224
NORM_MEAN = [0.5, 0.5, 0.5]
NORM_STD = [0.5, 0.5, 0.5]


def resolve_repo_root(start: Path | None = None) -> Path:
    """Resolve the marslens repository root containing data/ and cnn/."""
    cwd = (start or Path.cwd()).resolve()
    for candidate in (cwd, cwd / "marslens", cwd.parent):
        if (candidate / "cnn").is_dir() and (candidate / "data").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not locate marslens repo root (with cnn/ and data/) from {cwd}"
    )


def find_image_dir(data_dir: Path) -> Path:
    """Locate the extracted HiRISE directory containing real .jpg files under data/."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    for path in sorted(data_dir.rglob("*")):
        if not path.is_dir() or "__MACOSX" in path.parts:
            continue
        for img in path.glob("*.jpg"):
            if not img.name.startswith("._"):
                return path
    raise FileNotFoundError(f"No directory with .jpg images found under {data_dir}")


def build_transforms(split: str) -> transforms.Compose:
    """Build deterministic (val/test) or lightly augmented (train) transforms.

    Train avoids 90-degree rotations and flips because rotated/flipped copies
    already exist in the HiRISE v3.2 dataset.
    """
    common_tail = [
        transforms.ToTensor(),
        transforms.Normalize(mean=NORM_MEAN, std=NORM_STD),
    ]
    if split == "train":
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            *common_tail,
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        *common_tail,
    ])


class HiRISEDataset(Dataset):
    """PyTorch Dataset for HiRISE v3.2 terrain crops."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: Path,
        transform: transforms.Compose,
        mode: ModeType = "multiclass",
    ) -> None:
        self.filenames = df["filename"].tolist()
        self.class_ids = df["class_id"].astype(int).tolist()
        self.class_names = df["class_name"].astype(str).tolist()
        self.image_dir = image_dir
        self.transform = transform
        self.mode = mode

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_dir / self.filenames[idx]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            tensor = self.transform(rgb)

        if self.mode == "binary_crater":
            is_crater = 1.0 if self.class_names[idx] == "crater" else 0.0
            target = torch.tensor(is_crater, dtype=torch.float32)
        else:
            target = torch.tensor(self.class_ids[idx], dtype=torch.long)

        return tensor, target


def load_manifest(
    artifacts_dir: Path,
    dev_subset: bool = False,
) -> pd.DataFrame:
    """Load manifest_dev.csv or manifest_full.csv from cnn/artifacts/."""
    filename = "manifest_dev.csv" if dev_subset else "manifest_full.csv"
    manifest_path = artifacts_dir / filename
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. Run 01_data_exploration.ipynb first."
        )
    df = pd.read_csv(manifest_path)
    required = {"filename", "class_id", "class_name", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {manifest_path} missing columns: {sorted(missing)}")
    return df


def load_class_weights(
    artifacts_dir: Path,
    mode: ModeType = "multiclass",
) -> tuple[torch.Tensor | None, float | None, dict[int, str]]:
    """Load balanced class weights and class map from cnn/artifacts/class_weights.json.

    Returns (multiclass_weights, binary_pos_weight, id_to_name).
    """
    cw_path = artifacts_dir / "class_weights.json"
    if not cw_path.is_file():
        raise FileNotFoundError(f"Class weights not found: {cw_path}")

    raw = json.loads(cw_path.read_text(encoding="utf-8"))
    sorted_ids = sorted(int(k) for k in raw.keys())
    id_to_name = {cid: str(raw[str(cid)]["class_name"]) for cid in sorted_ids}

    if mode == "binary_crater":
        pos_count = sum(
            int(raw[str(cid)]["train_count"])
            for cid in sorted_ids
            if raw[str(cid)]["class_name"] == "crater"
        )
        neg_count = sum(
            int(raw[str(cid)]["train_count"])
            for cid in sorted_ids
            if raw[str(cid)]["class_name"] != "crater"
        )
        pos_weight = float(neg_count / max(pos_count, 1))
        return None, pos_weight, id_to_name

    weights = torch.tensor(
        [float(raw[str(cid)]["weight"]) for cid in sorted_ids],
        dtype=torch.float32,
    )
    return weights, None, id_to_name


def create_dataloaders(
    repo_root: Path | None = None,
    dev_subset: bool = False,
    smoke_test: bool = False,
    smoke_train_limit: int = 2000,
    batch_size: int = 128,
    mode: ModeType = "multiclass",
    num_workers: int = 2,
    seed: int = 42,
) -> dict[str, DataLoader]:
    """Create train, val, and test DataLoaders from official split manifests."""
    root = resolve_repo_root(repo_root)
    artifacts_dir = root / "cnn" / "artifacts"
    data_dir = root / "data"
    image_dir = find_image_dir(data_dir)

    use_dev = dev_subset or smoke_test
    df = load_manifest(artifacts_dir, dev_subset=use_dev)

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()

    if smoke_test and len(train_df) > smoke_train_limit:
        train_df = train_df.sample(n=smoke_train_limit, random_state=seed).reset_index(drop=True)

    loaders: dict[str, DataLoader] = {}
    for split_name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        ds = HiRISEDataset(
            df=split_df,
            image_dir=image_dir,
            transform=build_transforms(split_name),
            mode=mode,
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=(num_workers > 0),
        )
    return loaders

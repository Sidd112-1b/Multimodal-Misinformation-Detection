"""Dataset, image-manifest, and PyTorch DataLoader helpers."""

import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


ImageFile.LOAD_TRUNCATED_IMAGES = True
PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
DEFAULT_IMAGE_MANIFEST = PROCESSED_DIR / "image_manifest.json"


def load_or_build_image_manifest(
    image_dir: Path,
    manifest_path: Path = DEFAULT_IMAGE_MANIFEST,
    refresh: bool = False,
) -> set[str]:
    """Return IDs of non-empty JPG files, caching the filename scan between runs."""

    image_dir = image_dir.expanduser().resolve()
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")

    if manifest_path.exists() and not refresh:
        try:
            cached = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                cached.get("image_dir") == str(image_dir)
                and cached.get("version") == 1
                and isinstance(cached.get("ids"), list)
            ):
                ids = set(cached["ids"])
                print(f"Loaded image manifest with {len(ids):,} files: {manifest_path}")
                return ids
        except (OSError, json.JSONDecodeError, AttributeError):
            pass

    image_ids = set()
    with os.scandir(image_dir) as entries:
        for entry in tqdm(entries, desc="Indexing image filenames", unit="file"):
            if entry.is_file() and entry.name.lower().endswith(".jpg"):
                try:
                    if entry.stat().st_size > 0:
                        image_ids.add(Path(entry.name).stem)
                except OSError:
                    continue

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {"version": 1, "image_dir": str(image_dir), "ids": sorted(image_ids)},
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    print(f"Saved image manifest with {len(image_ids):,} files: {manifest_path}")
    return image_ids


def load_image_frame(
    split: str,
    label_column: str,
    image_dir: Path,
    available_image_ids: set[str] | None = None,
    data_fraction: float = 1.0,
    random_state: int = 42,
) -> pd.DataFrame:
    """Filter by the filename manifest, then stratify before creating image paths."""

    if not 0 < data_fraction <= 1:
        raise ValueError("data_fraction must be greater than 0 and at most 1.")

    path = PROCESSED_DIR / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run src/data/preprocess_dataset.py first."
        )

    frame = pd.read_csv(path, usecols=["id", label_column])
    frame["id"] = frame["id"].fillna("").astype(str).str.strip()
    frame["label"] = pd.to_numeric(frame[label_column], errors="coerce")
    frame = frame.dropna(subset=["label"])
    frame["label"] = frame["label"].astype(int)

    if available_image_ids is not None:
        frame = frame.loc[frame["id"].isin(available_image_ids)]
    else:
        frame["image_path"] = frame["id"].map(lambda value: image_dir / f"{value}.jpg")
        available = pd.Series(
            [
                path.is_file() and path.stat().st_size > 0
                for path in tqdm(
                    frame["image_path"],
                    desc=f"Checking {split} images",
                    unit="image",
                    leave=False,
                )
            ],
            index=frame.index,
        )
        frame = frame.loc[available]

    available_rows = len(frame)
    if not available_rows:
        result = frame.loc[:, ["id", "label"]].copy()
        result["image_path"] = pd.Series(dtype=object)
        result.attrs["available_rows"] = 0
        return result

    if data_fraction < 1:
        target_rows = min(
            available_rows,
            max(frame["label"].nunique(), round(available_rows * data_fraction)),
        )
        try:
            frame, _ = train_test_split(
                frame,
                train_size=target_rows,
                stratify=frame["label"],
                random_state=random_state,
            )
        except ValueError as error:
            raise ValueError(
                f"Could not take a stratified {data_fraction:.0%} sample from the "
                f"{split} image split. Increase the sample fraction."
            ) from error

    frame["image_path"] = frame["id"].map(lambda value: image_dir / f"{value}.jpg")
    result = frame.loc[:, ["id", "label", "image_path"]].reset_index(drop=True)
    result.attrs["available_rows"] = available_rows
    return result


def sample_image_frame(
    frame: pd.DataFrame,
    sample_size: int | None,
    random_state: int,
) -> pd.DataFrame:
    """Use one strict, reproducible stratified training-row cap for both CNNs."""

    if sample_size is None or sample_size >= len(frame):
        return frame
    if sample_size < frame["label"].nunique():
        raise ValueError("--sample-size must be at least the number of label classes.")
    try:
        sampled, _ = train_test_split(
            frame,
            train_size=sample_size,
            stratify=frame["label"],
            random_state=random_state,
        )
    except ValueError as error:
        raise ValueError(
            "Could not take a stratified training-image sample. Increase --sample-size."
        ) from error
    return sampled.reset_index(drop=True)


def image_id_fingerprint(frame: pd.DataFrame) -> str:
    """Return a stable digest for comparing the selected image IDs across models."""

    selected_ids = sorted(frame["id"].astype(str).tolist())
    return hashlib.sha256("\n".join(selected_ids).encode("utf-8")).hexdigest()


class FakedditImageDataset(Dataset):
    """Read one image record and apply a torchvision transform."""

    def __init__(self, frame: pd.DataFrame, transform: Callable):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        try:
            with Image.open(row["image_path"]) as image:
                image = image.convert("RGB")
                tensor = self.transform(image)
            if not isinstance(tensor, torch.Tensor):
                tensor = torch.as_tensor(tensor)
            return tensor, int(row["label"])
        except (OSError, ValueError, RuntimeError):
            return None


def drop_invalid_items(batch):
    """Drop unreadable images without terminating the training process."""

    valid = [item for item in batch if item is not None]
    if not valid:
        return None
    images, labels = zip(*valid)
    return torch.stack(images), torch.tensor(labels, dtype=torch.long)


def make_torch_loader(
    frame: pd.DataFrame,
    transform: Callable,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: Optional[int] = None,
) -> DataLoader:
    """Create a PyTorch DataLoader for image training or evaluation."""

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    dataset = FakedditImageDataset(frame, transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        collate_fn=drop_invalid_items,
    )

"""Combine saved DistilBERT and EfficientNet predictions by late fusion."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFile
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_SOURCE_DIR = PROJECT_ROOT / "src" / "data"
if str(DATA_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_SOURCE_DIR))

from image_dataset import DEFAULT_IMAGE_MANIFEST, load_or_build_image_manifest
from model_utils import classification_metrics, save_evaluation_plots


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_IMAGE_DIR = Path("E:/NNDL_Project_Data/Fakeddit/images")
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "final"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "metrics"
DEFAULT_PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
DEFAULT_PREDICTIONS_DIR = PROJECT_ROOT / "results" / "predictions" / "late_fusion"
TEXT_COLUMN = "clean_title"
LABEL_COLUMNS = ("2_way_label", "3_way_label", "6_way_label")
ImageFile.LOAD_TRUNCATED_IMAGES = True
MAX_IMAGE_PIXELS = 80_000_000


class PairedPostDataset(Dataset):
    """Yield text and image inputs for the same post ID."""

    def __init__(self, frame: pd.DataFrame, image_transform):
        self.records = frame.to_dict("records")
        self.image_transform = image_transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        try:
            with Image.open(row["image_path"]) as image:
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    return None
                image_tensor = self.image_transform(image.convert("RGB"))
            return row["id"], row[TEXT_COLUMN], int(row["label"]), image_tensor
        except (OSError, ValueError, RuntimeError, Image.DecompressionBombError):
            return None


class PairedCollator:
    """Dynamically pad text and discard any unreadable image rows as pairs."""

    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch):
        valid = [row for row in batch if row is not None]
        if not valid:
            return None
        ids, texts, labels, images = zip(*valid)
        tokens = self.tokenizer(
            list(texts),
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt",
        )
        return {
            "ids": list(ids),
            "labels": torch.tensor(labels, dtype=torch.long),
            "images": torch.stack(images),
            "tokens": tokens,
        }


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA-enabled NVIDIA device is available.")
    return torch.device(requested)


def load_paired_split(
    split: str,
    label_column: str,
    image_dir: Path,
    available_image_ids: set[str],
    data_fraction: float,
    random_state: int,
) -> tuple[pd.DataFrame, int]:
    """Load a reproducible stratified sample containing both modalities."""

    path = PROCESSED_DIR / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run src/data/preprocess_dataset.py first.")

    frame = pd.read_csv(path, usecols=["id", TEXT_COLUMN, label_column])
    frame["id"] = frame["id"].fillna("").astype(str).str.strip()
    frame[TEXT_COLUMN] = frame[TEXT_COLUMN].fillna("").astype(str)
    frame["label"] = pd.to_numeric(frame[label_column], errors="coerce")
    frame = frame.dropna(subset=["label"])
    frame["label"] = frame["label"].astype(int)
    frame = frame.loc[frame["id"].isin(available_image_ids)]
    frame = frame.drop_duplicates(subset="id").reset_index(drop=True)
    available_rows = len(frame)
    if available_rows == 0:
        raise RuntimeError(f"No paired {split} posts with available images were found.")

    if data_fraction < 1:
        sample_rows = min(
            available_rows,
            max(frame["label"].nunique(), round(available_rows * data_fraction)),
        )
        try:
            frame, _ = train_test_split(
                frame,
                train_size=sample_rows,
                stratify=frame["label"],
                random_state=random_state,
            )
        except ValueError as error:
            raise ValueError(
                f"Could not take a stratified {data_fraction:.0%} paired sample "
                f"from {split}. Increase --data-fraction."
            ) from error

    frame["image_path"] = frame["id"].map(lambda post_id: image_dir / f"{post_id}.jpg")
    return frame.reset_index(drop=True), available_rows


def predict_paired(
    frame: pd.DataFrame,
    tokenizer,
    text_model,
    image_model,
    image_transform,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_length: int,
    description: str,
) -> dict[str, object]:
    dataset = PairedPostDataset(frame, image_transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=PairedCollator(tokenizer, max_length),
    )
    ids_all, labels_all, text_probs_all, image_probs_all = [], [], [], []
    text_model.eval()
    image_model.eval()

    with torch.inference_mode():
        for batch in tqdm(loader, desc=description, unit="batch"):
            if batch is None:
                continue
            tokens = {
                key: value.to(device, non_blocking=True)
                for key, value in batch["tokens"].items()
            }
            images = batch["images"].to(device, non_blocking=True)
            text_probabilities = torch.softmax(text_model(**tokens).logits, dim=1)
            image_probabilities = torch.softmax(image_model(images), dim=1)
            ids_all.extend(batch["ids"])
            labels_all.extend(batch["labels"].tolist())
            text_probs_all.extend(text_probabilities.cpu().tolist())
            image_probs_all.extend(image_probabilities.cpu().tolist())

    successful_rows = len(ids_all)
    skipped_rows = len(frame) - successful_rows
    if successful_rows == 0:
        raise RuntimeError(
            f"No readable paired images were available in the {description} split. "
            "Check the image drive and file integrity."
        )
    return {
        "ids": ids_all,
        "labels": np.asarray(labels_all, dtype=np.int64),
        "text_probabilities": np.asarray(text_probs_all, dtype=np.float32),
        "image_probabilities": np.asarray(image_probs_all, dtype=np.float32),
        "requested_rows": len(frame),
        "rows": successful_rows,
        "skipped_image_rows": skipped_rows,
    }


def prediction_frame(predictions: dict[str, object], fused: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "id": predictions["ids"],
            "true_label": predictions["labels"],
            "text_prediction": predictions["text_probabilities"].argmax(axis=1),
            "image_prediction": predictions["image_probabilities"].argmax(axis=1),
            "fused_prediction": fused.argmax(axis=1),
        }
    )
    for modality in ("text", "image", "fused"):
        probabilities = (
            predictions[f"{modality}_probabilities"] if modality != "fused" else fused
        )
        for class_id in range(probabilities.shape[1]):
            frame[f"{modality}_prob_{class_id}"] = probabilities[:, class_id]
    return frame


def fuse_and_evaluate(args: argparse.Namespace, label_column: str) -> dict[str, object]:
    suffix = label_column.replace("_", "")
    text_model_dir = args.model_dir / f"distilbert_text_{suffix}"
    image_checkpoint_path = args.model_dir / f"efficientnet_b0_{suffix}.pt"
    if not text_model_dir.is_dir():
        raise FileNotFoundError(f"DistilBERT checkpoint not found: {text_model_dir}")
    if not image_checkpoint_path.is_file():
        raise FileNotFoundError(
            f"EfficientNet checkpoint not found: {image_checkpoint_path}. "
            "Train that label task first; late fusion reuses its saved checkpoint."
        )

    device = select_device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(text_model_dir, local_files_only=True)
    text_model = AutoModelForSequenceClassification.from_pretrained(
        text_model_dir, local_files_only=True
    ).to(device)
    image_checkpoint = torch.load(
        image_checkpoint_path, map_location="cpu", weights_only=True
    )
    if image_checkpoint.get("label_column") != label_column:
        raise ValueError(f"EfficientNet checkpoint does not match {label_column}.")
    image_model = efficientnet_b0(weights=None)
    image_model.classifier[1] = torch.nn.Linear(
        image_model.classifier[1].in_features, int(image_checkpoint["num_classes"])
    )
    image_model.load_state_dict(image_checkpoint["state_dict"])
    image_model = image_model.to(device)
    num_classes = int(image_checkpoint["num_classes"])
    if text_model.config.num_labels != num_classes:
        raise ValueError("DistilBERT and EfficientNet checkpoints have different class counts.")

    image_dir = args.image_dir.expanduser().resolve()
    available_image_ids = load_or_build_image_manifest(
        image_dir, args.image_manifest, refresh=args.refresh_image_manifest
    )
    image_transform = EfficientNet_B0_Weights.DEFAULT.transforms()
    split_predictions = {}
    available_rows = {}
    for split_index, split in enumerate(("validation", "test"), start=1):
        frame, available_rows[split] = load_paired_split(
            split,
            label_column,
            image_dir,
            available_image_ids,
            args.data_fraction,
            args.random_state + split_index,
        )
        split_predictions[split] = predict_paired(
            frame,
            tokenizer,
            text_model,
            image_model,
            image_transform,
            device,
            args.batch_size,
            args.num_workers,
            args.max_length,
            f"Predicting {split}",
        )

    validation = split_predictions["validation"]
    candidates = []
    for text_weight in np.linspace(0.0, 1.0, 21):
        probabilities = (
            text_weight * validation["text_probabilities"]
            + (1.0 - text_weight) * validation["image_probabilities"]
        )
        metrics = classification_metrics(validation["labels"], probabilities, num_classes)
        candidates.append((
            metrics["macro_f1"],
            metrics["accuracy"],
            -abs(text_weight - 0.5),
            float(text_weight),
            metrics,
        ))
    _, _, _, best_text_weight, validation_fused_metrics = max(candidates, key=lambda item: item[:3])
    image_weight = 1.0 - best_text_weight

    test = split_predictions["test"]
    test_fused_probabilities = (
        best_text_weight * test["text_probabilities"]
        + image_weight * test["image_probabilities"]
    )
    test_metrics = {
        "distilbert": classification_metrics(
            test["labels"], test["text_probabilities"], num_classes
        ),
        "efficientnet": classification_metrics(
            test["labels"], test["image_probabilities"], num_classes
        ),
        "late_fusion": classification_metrics(
            test["labels"], test_fused_probabilities, num_classes
        ),
    }
    validation_metrics = {
        "distilbert": classification_metrics(
            validation["labels"], validation["text_probabilities"], num_classes
        ),
        "efficientnet": classification_metrics(
            validation["labels"], validation["image_probabilities"], num_classes
        ),
        "late_fusion": validation_fused_metrics,
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.plots_dir.mkdir(parents=True, exist_ok=True)
    args.predictions_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = save_evaluation_plots(
        test["labels"],
        test_fused_probabilities,
        args.plots_dir,
        "distilbert_efficientnet_late_fusion",
        label_column,
    )
    prediction_paths = {}
    for split in ("validation", "test"):
        current = split_predictions[split]
        fused = (
            best_text_weight * current["text_probabilities"]
            + image_weight * current["image_probabilities"]
        )
        prediction_path = args.predictions_dir / f"late_fusion_{suffix}_{split}.csv"
        prediction_frame(current, fused).to_csv(prediction_path, index=False)
        prediction_paths[split] = str(prediction_path)

    result_path = args.results_dir / f"late_fusion_{suffix}.json"
    metrics = {
        "task": "late_fusion_distilbert_efficientnet_b0",
        "label_column": label_column,
        "device": str(device),
        "data_fraction_per_split": args.data_fraction,
        "random_state": args.random_state,
        "text_weight": best_text_weight,
        "image_weight": image_weight,
        "weight_selection": "validation macro F1 grid search in 0.05 increments",
        "available_paired_rows": available_rows,
        "validation_rows_used": validation["rows"],
        "test_rows_used": test["rows"],
        "skipped_unreadable_images": {
            "validation": validation["skipped_image_rows"],
            "test": test["skipped_image_rows"],
        },
        "validation": validation_metrics,
        "test": test_metrics,
        "plots": plot_paths,
        "prediction_files": prediction_paths,
        "text_checkpoint": str(text_model_dir),
        "image_checkpoint": str(image_checkpoint_path),
    }
    metrics["result_path"] = str(result_path)
    result_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-column", choices=("all", "2_way_label", "3_way_label"), default="all")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--image-manifest", type=Path, default=DEFAULT_IMAGE_MANIFEST)
    parser.add_argument("--refresh-image-manifest", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    parser.add_argument("--predictions-dir", type=Path, default=DEFAULT_PREDICTIONS_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--data-fraction", type=float, default=1.0)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_length < 1:
        parser.error("--batch-size and --max-length must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    if not 0 < args.data_fraction <= 1:
        parser.error("--data-fraction must be greater than 0 and at most 1")
    return args


if __name__ == "__main__":
    args = parse_args()
    columns = ("2_way_label", "3_way_label") if args.label_column == "all" else (args.label_column,)
    refresh_manifest = args.refresh_image_manifest
    for column in columns:
        args.refresh_image_manifest = refresh_manifest
        output = fuse_and_evaluate(args, column)
        refresh_manifest = False
        print(f"[{column}] Late fusion completed.")
        print(f"  Text weight: {output['text_weight']:.2f}")
        print(f"  Image weight: {output['image_weight']:.2f}")
        for model_name, scores in output["test"].items():
            print(
                f"  {model_name} test accuracy: {scores['accuracy']:.4f}; "
                f"macro F1: {scores['macro_f1']:.4f}; "
                f"ROC-AUC: {scores['roc_auc_macro_ovr']}"
            )
        print(f"  Metrics: {output['result_path']}")
        print(f"  Predictions: {output['prediction_files']}")

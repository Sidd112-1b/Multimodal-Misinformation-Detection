"""Train a classification head over a frozen DistilBERT encoder."""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from model_utils import classification_metrics, save_evaluation_plots, save_learning_curves


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "metrics"
DEFAULT_PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "final"
MODEL_NAME = "distilbert-base-uncased"
TEXT_COLUMN = "clean_title"
LABEL_COLUMNS = ("2_way_label", "3_way_label", "6_way_label")


class TitleDataset(Dataset):
    def __init__(self, texts: pd.Series, labels: pd.Series):
        self.texts = texts.astype(str).tolist()
        self.labels = labels.astype(int).tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.texts[index], self.labels[index]


def load_split(split: str, label_column: str):
    path = PROCESSED_DIR / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run src/data/preprocess_dataset.py first.")
    frame = pd.read_csv(path, usecols=[TEXT_COLUMN, label_column])
    frame[label_column] = pd.to_numeric(frame[label_column], errors="coerce")
    frame = frame.dropna(subset=[label_column]).reset_index(drop=True)
    texts = frame[TEXT_COLUMN].fillna("").astype(str)
    labels = frame[label_column].astype(int)
    return texts, labels


def sample_rows(
    texts,
    labels,
    data_fraction: float,
    sample_size: int | None,
    random_state: int,
):
    target_size = len(texts)
    if data_fraction < 1:
        target_size = max(labels.nunique(), round(target_size * data_fraction))
    if sample_size is not None:
        target_size = min(target_size, sample_size)
    target_size = min(target_size, len(texts))
    if target_size >= len(texts):
        return texts, labels
    indices, _ = train_test_split(
        np.arange(len(labels)),
        train_size=target_size,
        stratify=labels,
        random_state=random_state,
    )
    return texts.iloc[indices].reset_index(drop=True), labels.iloc[indices].reset_index(drop=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA-enabled NVIDIA device is available.")
    return torch.device(requested)


def make_collator(tokenizer, max_length: int):
    def collate(batch):
        texts, labels = zip(*batch)
        encoded = tokenizer(
            list(texts),
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(labels, dtype=torch.long)
        return encoded
    return collate


def make_loader(texts, labels, tokenizer, args, shuffle: bool, seed: int | None = None):
    generator = None
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TitleDataset(texts, labels),
        batch_size=args.batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=args.num_workers,
        collate_fn=make_collator(tokenizer, args.max_length),
        pin_memory=torch.cuda.is_available(),
    )


def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    present = counts > 0
    weights = np.ones(num_classes, dtype=np.float64)
    weights[present] = len(labels) / (present.sum() * counts[present])
    return torch.tensor(weights, dtype=torch.float32)


def evaluate(
    model,
    loader,
    device,
    loss_function,
    progress_description: str = "Evaluating",
):
    model.eval()
    total_loss = 0.0
    rows = 0
    labels_all, probabilities_all = [], []
    progress = tqdm(
        loader,
        desc=progress_description,
        unit="batch",
        leave=progress_description.startswith("Testing"),
    )
    with torch.no_grad():
        for batch in progress:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            labels = batch.pop("labels")
            logits = model(**batch).logits
            loss = loss_function(logits, labels)
            probabilities = torch.softmax(logits, dim=1)
            rows += labels.size(0)
            total_loss += float(loss.item()) * labels.size(0)
            labels_all.extend(labels.cpu().tolist())
            probabilities_all.extend(probabilities.cpu().tolist())
            progress.set_postfix(loss=f"{total_loss / rows:.4f}")
    if rows == 0:
        raise RuntimeError("Cannot evaluate an empty split.")
    return {
        "loss": total_loss / rows,
        "labels": np.asarray(labels_all, dtype=np.int64),
        "probabilities": np.asarray(probabilities_all, dtype=np.float32),
    }


def train_epoch(
    model, loader, device, loss_function, optimizer, scheduler, epoch: int, epochs: int
):
    model.train()
    # Keep the frozen encoder deterministic while training the head's dropout layers.
    model.distilbert.eval()
    total_loss = 0.0
    rows = 0
    progress = tqdm(
        loader, desc=f"Training {epoch}/{epochs}", unit="batch", leave=False
    )
    for batch in progress:
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        labels = batch.pop("labels")
        optimizer.zero_grad(set_to_none=True)
        logits = model(**batch).logits
        loss = loss_function(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        rows += labels.size(0)
        total_loss += float(loss.item()) * labels.size(0)
        progress.set_postfix(loss=f"{total_loss / rows:.4f}")
    if rows == 0:
        raise RuntimeError("Cannot train on an empty split.")
    return total_loss / rows


def train_and_evaluate(args: argparse.Namespace, label_column: str) -> Dict[str, object]:
    set_seed(args.random_state)
    device = select_device(args.device)
    with tqdm(total=3, desc="Loading dataset splits", unit="split") as loading:
        train_text, train_labels = load_split("train", label_column)
        loading.update(1)
        validation_text, validation_labels = load_split("validation", label_column)
        loading.update(1)
        test_text, test_labels = load_split("test", label_column)
        loading.update(1)
    available_train_rows = len(train_text)
    available_validation_rows = len(validation_text)
    available_test_rows = len(test_text)
    train_text, train_labels = sample_rows(
        train_text, train_labels, args.data_fraction, args.sample_size, args.random_state
    )
    validation_text, validation_labels = sample_rows(
        validation_text, validation_labels, args.data_fraction, None, args.random_state + 1
    )
    test_text, test_labels = sample_rows(
        test_text, test_labels, args.data_fraction, None, args.random_state + 2
    )
    num_classes = int(max(train_labels.max(), validation_labels.max(), test_labels.max()) + 1)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader = make_loader(
        train_text, train_labels, tokenizer, args, True, args.random_state
    )
    validation_loader = make_loader(validation_text, validation_labels, tokenizer, args, False)
    test_loader = make_loader(test_text, test_labels, tokenizer, args, False)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=num_classes
    ).to(device)
    for parameter in model.distilbert.parameters():
        parameter.requires_grad = False
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    total_parameter_count = sum(parameter.numel() for parameter in model.parameters())

    class_weights = (
        compute_class_weights(train_labels.to_numpy(), num_classes).to(device)
        if args.class_weight == "balanced" else None
    )
    loss_function = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_scale(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return float(step + 1) / warmup_steps
        return max(0.0, float(total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    history = {
        "train_loss": [],
        "validation_loss": [],
        "validation_macro_f1": [],
        "validation_accuracy": [],
    }
    best_score = -1.0
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    for epoch in range(args.epochs):
        train_loss = train_epoch(
            model, train_loader, device, loss_function, optimizer, scheduler,
            epoch + 1, args.epochs,
        )
        validation_result = evaluate(
            model, validation_loader, device, loss_function,
            progress_description=f"Validation {epoch + 1}/{args.epochs}",
        )
        validation_metrics = classification_metrics(
            validation_result["labels"], validation_result["probabilities"], num_classes
        )
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_result["loss"])
        history["validation_macro_f1"].append(validation_metrics["macro_f1"])
        history["validation_accuracy"].append(validation_metrics["accuracy"])
        print(
            f"Epoch {epoch + 1}/{args.epochs} - loss: {train_loss:.4f} - "
            f"val_loss: {validation_result['loss']:.4f} - "
            f"val_macro_f1: {validation_metrics['macro_f1']:.4f}"
        )

        if validation_metrics["macro_f1"] > best_score + 1e-6:
            best_score = validation_metrics["macro_f1"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch + 1
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.early_stopping_patience:
                print(f"Early stopping after epoch {epoch + 1}; best epoch was {best_epoch}.")
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    validation_result = evaluate(
        model, validation_loader, device, loss_function,
        progress_description="Validation (best checkpoint)",
    )
    test_result = evaluate(
        model, test_loader, device, loss_function,
        progress_description="Testing",
    )
    validation_metrics = classification_metrics(
        validation_result["labels"], validation_result["probabilities"], num_classes
    )
    test_metrics = classification_metrics(
        test_result["labels"], test_result["probabilities"], num_classes
    )

    suffix = label_column.replace("_", "")
    model_name = "distilbert_text"
    plot_paths = save_evaluation_plots(
        test_result["labels"], test_result["probabilities"],
        args.plots_dir, model_name, label_column,
    )
    learning_curve_path = args.plots_dir / f"{model_name}_{suffix}_learning_curves.png"
    save_learning_curves(history, learning_curve_path, f"DistilBERT ({label_column})")
    plot_paths["learning_curves"] = str(learning_curve_path)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model_dir / f"distilbert_text_{suffix}"
    model_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_path)
    tokenizer.save_pretrained(model_path)
    metrics = {
        "task": "text_only_distilbert",
        "architecture": MODEL_NAME,
        "backbone_frozen": True,
        "trainable_parameter_count": trainable_parameter_count,
        "total_parameter_count": total_parameter_count,
        "label_column": label_column,
        "text_column": TEXT_COLUMN,
        "device": str(device),
        "random_state": args.random_state,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "epochs_requested": args.epochs,
        "epochs_completed": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "early_stopping_patience": args.early_stopping_patience,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "num_workers": args.num_workers,
        "class_weight": args.class_weight,
        "data_fraction_per_split": args.data_fraction,
        "available_rows": {
            "train": available_train_rows,
            "validation": available_validation_rows,
            "test": available_test_rows,
        },
        "train_sample_size": len(train_text),
        "history": history,
        "validation": validation_metrics,
        "test": test_metrics,
        "plots": plot_paths,
        "model_path": str(model_path),
    }
    result_path = args.results_dir / f"distilbert_text_{suffix}.json"
    metrics["result_path"] = str(result_path)
    result_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-column", choices=("all",) + LABEL_COLUMNS, default="all")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument(
        "--data-fraction",
        type=float,
        default=1.0,
        help="Stratified fraction used in train, validation, and test (default: 1.0).",
    )
    parser.add_argument("--class-weight", choices=("none", "balanced"), default="none")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    if min(args.batch_size, args.epochs, args.early_stopping_patience, args.max_length) < 1:
        parser.error("batch size, epochs, patience, and max length must be positive")
    if args.num_workers < 0 or not 0 <= args.warmup_ratio < 1:
        parser.error("num-workers must be nonnegative and warmup-ratio must be in [0, 1)")
    if not 0 < args.data_fraction <= 1:
        parser.error("--data-fraction must be greater than 0 and at most 1")
    return args


if __name__ == "__main__":
    args = parse_args()
    columns = LABEL_COLUMNS if args.label_column == "all" else (args.label_column,)
    for column in columns:
        output = train_and_evaluate(args, column)
        print(f"[{column}] DistilBERT best epoch: {output['best_epoch']}")
        print(f"  Device: {output['device']}")
        print(f"  Validation macro F1: {output['validation']['macro_f1']:.4f}")
        print(f"  Test accuracy: {output['test']['accuracy']:.4f}")
        print(f"  Test macro F1: {output['test']['macro_f1']:.4f}")
        print(f"  Test ROC-AUC (macro OVR): {output['test']['roc_auc_macro_ovr']}")
        print(f"  Test classification report:\n{output['test']['classification_report_text']}")
        print(f"  Metrics: {output['result_path']}")
        print(f"  Plots: {output['plots']}")
        print(f"  Model/tokenizer: {output['model_path']}")

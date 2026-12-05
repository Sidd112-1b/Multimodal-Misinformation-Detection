"""Fine-tune an ImageNet-pretrained EfficientNet-B0 on Fakeddit images."""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from tqdm.auto import tqdm
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_SOURCE_DIR = PROJECT_ROOT / "src" / "data"
if str(DATA_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_SOURCE_DIR))

from image_dataset import (
    DEFAULT_IMAGE_MANIFEST,
    image_id_fingerprint,
    load_image_frame,
    load_or_build_image_manifest,
    make_torch_loader,
    sample_image_frame,
)
from model_utils import classification_metrics, save_evaluation_plots, save_learning_curves


DEFAULT_IMAGE_DIR = Path("E:/NNDL_Project_Data/Fakeddit/images")
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "metrics"
DEFAULT_PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "final"
LABEL_COLUMNS = ("2_way_label", "3_way_label", "6_way_label")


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


def build_model(num_classes: int) -> torch.nn.Module:
    """Use pretrained features, fine-tune the last two blocks, and replace the head."""

    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for block in list(model.features.children())[-2:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    present = counts > 0
    weights = np.ones(num_classes, dtype=np.float64)
    weights[present] = len(labels) / (present.sum() * counts[present])
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(
    model: torch.nn.Module,
    loader,
    loss_function: torch.nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    progress_description: str = "Evaluating",
) -> Dict[str, object]:
    training = optimizer is not None
    model.train(training)
    if training:
        # Frozen early blocks, including their BatchNorm statistics, stay fixed.
        for block in list(model.features.children())[:-2]:
            block.eval()

    total_loss = 0.0
    total_rows = 0
    labels_all, probabilities_all = [], []
    context = torch.enable_grad() if training else torch.no_grad()
    progress = tqdm(
        loader,
        desc=progress_description,
        unit="batch",
        leave=progress_description.startswith("Testing"),
    )
    with context:
        for batch in progress:
            if batch is None:
                continue
            images, labels = batch
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_function(logits, labels)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    (p for p in model.parameters() if p.requires_grad), max_norm=1.0
                )
                optimizer.step()

            probabilities = torch.softmax(logits, dim=1)
            total_loss += float(loss.item()) * labels.size(0)
            total_rows += labels.size(0)
            labels_all.extend(labels.detach().cpu().tolist())
            probabilities_all.extend(probabilities.detach().cpu().tolist())
            progress.set_postfix(loss=f"{total_loss / total_rows:.4f}")

    if total_rows == 0:
        raise RuntimeError("No readable images were available in a data loader.")
    return {
        "loss": total_loss / total_rows,
        "labels": np.asarray(labels_all, dtype=np.int64),
        "probabilities": np.asarray(probabilities_all, dtype=np.float32),
        "rows": total_rows,
    }


def train_and_evaluate(args: argparse.Namespace, label_column: str) -> Dict[str, object]:
    set_seed(args.random_state)
    device = select_device(args.device)
    transform = EfficientNet_B0_Weights.DEFAULT.transforms()
    available_image_ids = load_or_build_image_manifest(
        args.image_dir,
        args.image_manifest,
        refresh=args.refresh_image_manifest,
    )
    with tqdm(total=3, desc="Loading image splits", unit="split") as loading:
        train_frame = load_image_frame(
            "train", label_column, args.image_dir, available_image_ids,
            args.data_fraction, args.random_state,
        )
        loading.update(1)
        validation_frame = load_image_frame(
            "validation", label_column, args.image_dir, available_image_ids,
            args.data_fraction, args.random_state + 1,
        )
        loading.update(1)
        test_frame = load_image_frame(
            "test", label_column, args.image_dir, available_image_ids,
            args.data_fraction, args.random_state + 2,
        )
        loading.update(1)
    if train_frame.empty or validation_frame.empty or test_frame.empty:
        raise RuntimeError(f"A dataset split has no usable images in {args.image_dir}.")

    available_train_rows = int(train_frame.attrs.get("available_rows", len(train_frame)))
    available_validation_rows = int(
        validation_frame.attrs.get("available_rows", len(validation_frame))
    )
    available_test_rows = int(test_frame.attrs.get("available_rows", len(test_frame)))
    train_frame = sample_image_frame(train_frame, args.sample_size, args.random_state)
    selected_id_hashes = {
        "train": image_id_fingerprint(train_frame),
        "validation": image_id_fingerprint(validation_frame),
        "test": image_id_fingerprint(test_frame),
    }
    num_classes = int(
        max(train_frame["label"].max(), validation_frame["label"].max(), test_frame["label"].max()) + 1
    )
    train_loader = make_torch_loader(
        train_frame, transform, args.batch_size, shuffle=True,
        num_workers=args.num_workers, seed=args.random_state,
    )
    validation_loader = make_torch_loader(
        validation_frame, transform, args.batch_size, num_workers=args.num_workers
    )
    test_loader = make_torch_loader(
        test_frame, transform, args.batch_size, num_workers=args.num_workers
    )

    model = build_model(num_classes).to(device)
    class_weights = (
        compute_class_weights(train_frame["label"].to_numpy(), num_classes).to(device)
        if args.class_weight == "balanced" else None
    )
    loss_function = torch.nn.CrossEntropyLoss(weight=class_weights)
    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    head_params = list(model.classifier.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_learning_rate},
            {"params": head_params, "lr": args.learning_rate},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )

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
        train_result = run_epoch(
            model, train_loader, loss_function, device, optimizer,
            progress_description=f"Training {epoch + 1}/{args.epochs}",
        )
        validation_result = run_epoch(
            model, validation_loader, loss_function, device,
            progress_description=f"Validation {epoch + 1}/{args.epochs}",
        )
        validation_metrics = classification_metrics(
            validation_result["labels"], validation_result["probabilities"], num_classes
        )
        history["train_loss"].append(float(train_result["loss"]))
        history["validation_loss"].append(float(validation_result["loss"]))
        history["validation_macro_f1"].append(validation_metrics["macro_f1"])
        history["validation_accuracy"].append(validation_metrics["accuracy"])
        scheduler.step(validation_result["loss"])
        print(
            f"Epoch {epoch + 1}/{args.epochs} - loss: {train_result['loss']:.4f} - "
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
    validation_result = run_epoch(
        model, validation_loader, loss_function, device,
        progress_description="Validation (best checkpoint)",
    )
    validation_metrics = classification_metrics(
        validation_result["labels"], validation_result["probabilities"], num_classes
    )
    test_result = run_epoch(
        model, test_loader, loss_function, device, progress_description="Testing"
    )
    test_metrics = classification_metrics(
        test_result["labels"], test_result["probabilities"], num_classes
    )

    suffix = label_column.replace("_", "")
    model_name = "efficientnet_b0"
    plot_paths = save_evaluation_plots(
        test_result["labels"], test_result["probabilities"],
        args.plots_dir, model_name, label_column,
    )
    learning_curve_path = args.plots_dir / f"{model_name}_{suffix}_learning_curves.png"
    save_learning_curves(history, learning_curve_path, f"EfficientNet-B0 ({label_column})")
    plot_paths["learning_curves"] = str(learning_curve_path)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "task": "image_only_efficientnet_b0",
        "architecture": "efficientnet_b0",
        "pretrained_weights": "imagenet",
        "label_column": label_column,
        "image_dir": str(args.image_dir),
        "device": str(device),
        "random_state": args.random_state,
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "epochs_completed": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "early_stopping_patience": args.early_stopping_patience,
        "learning_rate": args.learning_rate,
        "backbone_learning_rate": args.backbone_learning_rate,
        "weight_decay": args.weight_decay,
        "num_workers": args.num_workers,
        "class_weight": args.class_weight,
        "data_fraction_per_split": args.data_fraction,
        "image_manifest": str(args.image_manifest),
        "available_rows": {
            "train": available_train_rows,
            "validation": available_validation_rows,
            "test": available_test_rows,
        },
        "selected_rows_after_sampling": {
            "train": len(train_frame),
            "validation": len(validation_frame),
            "test": len(test_frame),
        },
        "selected_id_sha256": selected_id_hashes,
        "train_sample_size": len(train_frame),
        "history": history,
        "validation": validation_metrics,
        "test": test_metrics,
        "plots": plot_paths,
    }
    result_path = args.results_dir / f"efficientnet_b0_{suffix}.json"
    model_path = args.model_dir / f"efficientnet_b0_{suffix}.pt"
    metrics["result_path"] = str(result_path)
    metrics["model_path"] = str(model_path)
    result_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    torch.save(
        {
            "architecture": "efficientnet_b0",
            "num_classes": num_classes,
            "label_column": label_column,
            "best_epoch": best_epoch,
            "state_dict": best_state,
        },
        model_path,
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--label-column", choices=("all",) + LABEL_COLUMNS, default="all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--backbone-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument(
        "--data-fraction",
        type=float,
        default=1.0,
        help="Stratified fraction of available images used in each split (default: 1.0).",
    )
    parser.add_argument("--image-manifest", type=Path, default=DEFAULT_IMAGE_MANIFEST)
    parser.add_argument(
        "--refresh-image-manifest",
        action="store_true",
        help="Rescan the image directory and update the cached filename manifest.",
    )
    parser.add_argument("--class-weight", choices=("none", "balanced"), default="none")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.early_stopping_patience < 1:
        parser.error("epochs, batch size, and early-stopping patience must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    if not 0 < args.data_fraction <= 1:
        parser.error("--data-fraction must be greater than 0 and at most 1")
    return args


if __name__ == "__main__":
    args = parse_args()
    columns = LABEL_COLUMNS if args.label_column == "all" else (args.label_column,)
    refresh_manifest = args.refresh_image_manifest
    for column in columns:
        args.refresh_image_manifest = refresh_manifest
        output = train_and_evaluate(args, column)
        refresh_manifest = False
        print(f"[{column}] EfficientNet-B0 best epoch: {output['best_epoch']}")
        print(f"  Device: {output['device']}")
        print(f"  Validation macro F1: {output['validation']['macro_f1']:.4f}")
        print(f"  Test accuracy: {output['test']['accuracy']:.4f}")
        print(f"  Test macro F1: {output['test']['macro_f1']:.4f}")
        print(f"  Test ROC-AUC (macro OVR): {output['test']['roc_auc_macro_ovr']}")
        print(f"  Test classification report:\n{output['test']['classification_report_text']}")
        print(f"  Metrics: {output['result_path']}")
        print(f"  Plots: {output['plots']}")
        print(f"  Model: {output['model_path']}")

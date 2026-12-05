"""Shared metrics and plots for the neural-network model scripts."""

from pathlib import Path
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    num_classes: int,
) -> Dict[str, object]:
    """Calculate classification and ROC-AUC metrics from class probabilities."""

    label_values = list(range(num_classes))
    predictions = probabilities.argmax(axis=1)
    try:
        if num_classes == 2:
            roc_auc = float(roc_auc_score(labels, probabilities[:, 1]))
        else:
            roc_auc = float(
                roc_auc_score(
                    labels,
                    probabilities,
                    labels=label_values,
                    multi_class="ovr",
                    average="macro",
                )
            )
    except ValueError:
        roc_auc = None

    return {
        "rows": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=label_values, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, labels=label_values, average="weighted", zero_division=0)),
        "roc_auc_macro_ovr": roc_auc,
        "classification_report": classification_report(
            labels,
            predictions,
            labels=label_values,
            output_dict=True,
            zero_division=0,
        ),
        "classification_report_text": classification_report(
            labels,
            predictions,
            labels=label_values,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=label_values
        ).tolist(),
        "labels_in_matrix": label_values,
    }


def save_learning_curves(
    history: Dict[str, Sequence[float]],
    output_path: Path,
    title: str,
) -> None:
    """Save train/validation loss and validation classification metrics."""

    epochs = np.arange(1, len(history["train_loss"]) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train")
    axes[0].plot(epochs, history["validation_loss"], marker="o", label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy loss")
    axes[0].set_xticks(epochs)
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].plot(epochs, history["validation_macro_f1"], marker="o", label="Macro F1")
    axes[1].plot(epochs, history["validation_accuracy"], marker="o", label="Accuracy")
    axes[1].set(title="Validation performance", xlabel="Epoch", ylabel="Score")
    axes[1].set_xticks(epochs)
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    figure.suptitle(title)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_roc_curve(
    labels: np.ndarray,
    probabilities: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    """Save one-vs-rest ROC curves for classes represented in the split."""

    num_classes = probabilities.shape[1]
    figure, axis = plt.subplots(figsize=(7, 6))
    curves = []
    for class_id in range(num_classes):
        binary_labels = (labels == class_id).astype(np.uint8)
        if binary_labels.min() == binary_labels.max():
            continue
        false_positive_rate, true_positive_rate, _ = roc_curve(
            binary_labels, probabilities[:, class_id]
        )
        area = auc(false_positive_rate, true_positive_rate)
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"Class {class_id} (AUC={area:.3f})",
        )
        curves.append((false_positive_rate, true_positive_rate))

    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(
        title=title,
        xlabel="False positive rate",
        ylabel="True positive rate",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    axis.grid(alpha=0.25)
    if curves:
        axis.legend(loc="lower right", fontsize="small")
    else:
        axis.text(0.5, 0.5, "ROC unavailable: a class is missing", ha="center")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_confusion_plot(
    labels: np.ndarray,
    probabilities: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    """Save a compact confusion-matrix heatmap."""

    num_classes = probabilities.shape[1]
    matrix = confusion_matrix(labels, probabilities.argmax(axis=1), labels=range(num_classes))
    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    display = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(display, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        title=title,
        xlabel="Predicted class",
        ylabel="True class",
        xticks=range(num_classes),
        yticks=range(num_classes),
    )
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(num_classes):
        for column in range(num_classes):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=8,
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_evaluation_plots(
    labels: np.ndarray,
    probabilities: np.ndarray,
    plots_dir: Path,
    model_name: str,
    label_column: str,
) -> Dict[str, str]:
    """Write ROC and confusion plots and return their paths."""

    prefix = f"{model_name}_{label_column.replace('_', '')}"
    roc_path = plots_dir / f"{prefix}_test_roc_auc.png"
    confusion_path = plots_dir / f"{prefix}_test_confusion_matrix.png"
    save_roc_curve(labels, probabilities, roc_path, f"{model_name}: test ROC")
    save_confusion_plot(labels, probabilities, confusion_path, f"{model_name}: test confusion matrix")
    return {"roc_curve": str(roc_path), "confusion_matrix": str(confusion_path)}

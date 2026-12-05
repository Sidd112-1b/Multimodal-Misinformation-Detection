"""Train and evaluate a reproducible TF-IDF text-classification baseline."""

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from model_utils import classification_metrics, save_evaluation_plots


PROJECT_ROOT = Path(__file__).resolve().parents[2]


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "metrics"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "final"
DEFAULT_PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
TEXT_COLUMN = "clean_title"
LABEL_COLUMNS = ("2_way_label", "3_way_label", "6_way_label")


def load_processed_split(split: str, label_column: str) -> Tuple[pd.Series, pd.Series]:
    """Load the normalized title text and selected label from one split."""

    path = PROCESSED_DIR / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run src/data/preprocess_dataset.py first."
        )

    frame = pd.read_csv(path, usecols=[TEXT_COLUMN, label_column])
    text = frame[TEXT_COLUMN].fillna("").astype(str)
    labels = pd.to_numeric(frame[label_column], errors="coerce")
    valid = labels.notna()
    return text.loc[valid].reset_index(drop=True), labels.loc[valid].astype(int).reset_index(drop=True)


def sample_split(
    text: pd.Series,
    labels: pd.Series,
    data_fraction: float,
    sample_size: int | None,
    random_state: int,
) -> Tuple[pd.Series, pd.Series]:
    """Take a reproducible stratified fraction, with an optional row cap."""

    target_size = len(text)
    if data_fraction < 1:
        target_size = max(labels.nunique(), round(target_size * data_fraction))
    if sample_size is not None:
        target_size = min(target_size, sample_size)
    target_size = min(target_size, len(text))
    if target_size >= len(text):
        return text, labels

    indices, _ = train_test_split(
        np.arange(len(labels)),
        train_size=target_size,
        stratify=labels,
        random_state=random_state,
    )
    return text.iloc[indices].reset_index(drop=True), labels.iloc[indices].reset_index(drop=True)


def build_pipeline(
    max_features: int,
    max_iter: int,
    random_state: int,
    class_weight: str | None,
) -> Pipeline:
    """Build the text baseline as one serializable scikit-learn pipeline."""

    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight=class_weight,
                    max_iter=max_iter,
                    random_state=random_state,
                ),
            ),
        ]
    )


def train_and_evaluate(
    label_column: str,
    max_features: int,
    max_iter: int,
    sample_size: int | None,
    data_fraction: float,
    random_state: int,
    class_weight: str | None,
    results_dir: Path,
    plots_dir: Path,
    model_dir: Path,
) -> Dict[str, object]:
    """Train on the official training split and evaluate validation and test data."""

    train_text, train_labels = load_processed_split("train", label_column)
    validation_text, validation_labels = load_processed_split("validation", label_column)
    test_text, test_labels = load_processed_split("test", label_column)
    available_rows = {
        "train": len(train_text),
        "validation": len(validation_text),
        "test": len(test_text),
    }

    train_text, train_labels = sample_split(
        train_text, train_labels, data_fraction, sample_size, random_state
    )
    validation_text, validation_labels = sample_split(
        validation_text, validation_labels, data_fraction, None, random_state + 1
    )
    test_text, test_labels = sample_split(
        test_text, test_labels, data_fraction, None, random_state + 2
    )
    pipeline = build_pipeline(max_features, max_iter, random_state, class_weight)
    pipeline.fit(train_text, train_labels)
    num_classes = len(pipeline.named_steps["classifier"].classes_)
    validation_metrics = classification_metrics(
        validation_labels.to_numpy(), pipeline.predict_proba(validation_text), num_classes
    )
    test_metrics = classification_metrics(
        test_labels.to_numpy(), pipeline.predict_proba(test_text), num_classes
    )

    majority_label = int(train_labels.mode().iloc[0])
    majority_baseline = {
        "label": majority_label,
        "validation_accuracy": float((validation_labels == majority_label).mean()),
        "test_accuracy": float((test_labels == majority_label).mean()),
    }

    metrics = {
        "task": "text_only_tfidf_logistic_regression",
        "label_column": label_column,
        "text_column": TEXT_COLUMN,
        "random_state": random_state,
        "train_sample_size": int(len(train_text)),
        "max_features": max_features,
        "max_iter": max_iter,
        "class_weight": class_weight,
        "data_fraction_per_split": data_fraction,
        "available_rows": available_rows,
        "majority_baseline": majority_baseline,
        "validation": validation_metrics,
        "test": test_metrics,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / f"text_baseline_{label_column.replace('_', '')}.json"
    model_path = model_dir / f"text_baseline_{label_column.replace('_', '')}.pkl"
    plot_paths = save_evaluation_plots(
        test_labels.to_numpy(),
        pipeline.predict_proba(test_text),
        plots_dir,
        "tfidf_logistic_regression",
        label_column,
    )
    metrics["plots"] = plot_paths
    metrics["result_path"] = str(result_path)
    metrics["model_path"] = str(model_path)
    result_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--label-column",
        choices=("all",) + LABEL_COLUMNS,
        default="all",
        help="Label formulation to train, or 'all' to train all three.",
    )
    parser.add_argument("--max-features", type=int, default=100_000)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument(
        "--class-weight",
        choices=("none", "balanced"),
        default="none",
        help="Use balanced class weights as an optional comparison run.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional training-row limit for a quick smoke test.",
    )
    parser.add_argument(
        "--data-fraction",
        type=float,
        default=1.0,
        help="Stratified fraction used in train, validation, and test (default: 1.0).",
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--plots-dir", type=Path, default=DEFAULT_PLOTS_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    if not 0 < args.data_fraction <= 1:
        parser.error("--data-fraction must be greater than 0 and at most 1")
    if args.sample_size is not None and args.sample_size < 1:
        parser.error("--sample-size must be positive")
    return args


if __name__ == "__main__":
    args = parse_args()
    label_columns = LABEL_COLUMNS if args.label_column == "all" else (args.label_column,)
    for label_column in label_columns:
        output = train_and_evaluate(
            label_column=label_column,
            max_features=args.max_features,
            max_iter=args.max_iter,
            sample_size=args.sample_size,
            data_fraction=args.data_fraction,
            random_state=args.random_state,
            class_weight=None if args.class_weight == "none" else args.class_weight,
            results_dir=args.results_dir,
            plots_dir=args.plots_dir,
            model_dir=args.model_dir,
        )
        validation = output["validation"]
        test = output["test"]
        print(f"[{label_column}] Text baseline trained on {output['train_sample_size']:,} rows.")
        print(f"  Validation accuracy: {validation['accuracy']:.4f}")
        print(f"  Test accuracy:       {test['accuracy']:.4f}")
        print(f"  Test macro F1:       {test['macro_f1']:.4f}")
        print(f"  Test ROC-AUC (macro OVR): {test['roc_auc_macro_ovr']}")
        print(f"  Test classification report:\n{test['classification_report_text']}")
        print(
            f"  Majority baseline:   "
            f"{output['majority_baseline']['test_accuracy']:.4f} test accuracy"
        )
        print(f"  Metrics: {output['result_path']}")
        print(f"  Plots:   {output['plots']}")
        print(f"  Model:   {output['model_path']}")

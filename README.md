# Multimodal Misinformation Detection

A multimodal deep-learning project for detecting misinformation in online posts by combining written content, associated images, and post metadata.

The project uses the Fakeddit dataset and is being developed in stages. The current implementation includes dataset exploration, reproducible preprocessing, TF-IDF and DistilBERT text models, ResNet-18 and EfficientNet-B0 image models, and a late-fusion evaluation that combines DistilBERT and EfficientNet probabilities. Feature-level multimodal fusion and a demonstration application are later phases.

## Project objective

Online misinformation is often communicated through more than one medium. A misleading post may use sensational language, an unrelated image, or a combination of both. This project investigates whether combining textual and visual information can improve misinformation classification compared with using either modality alone.

The planned system will:

1. Explore the structure, quality, class balance, and relationships in the dataset.
2. Clean and standardize text, image references, metadata, labels, and comments.
3. Compare TF-IDF + logistic regression with a trained classification head over a frozen DistilBERT encoder.
4. Compare a frozen ResNet-18 baseline with fine-tuned EfficientNet-B0 for images.
5. Evaluate the models on official validation and test splits with reproducible metrics and plots.
6. Compare a validation-tuned late-fusion combination, then consider feature-level fusion and a demonstration interface.

Explainable AI is not part of the current project scope. Interpretability methods may be considered later, but the present work concentrates on data preparation, model performance, and comparison of modalities.

## Dataset

The project is designed around **Fakeddit**, a multimodal Reddit dataset containing submission text, image references, metadata, labels, and comments.

Each submission is identified by a submission ID. The main submission files and the comments file are joined through the submission ID fields.

The project uses the following raw files:

```text
data/raw/fakeddit/
├── multimodal_train.tsv
├── multimodal_validate.tsv
├── multimodal_test_public.tsv
└── all_comments.tsv
```

The submission data includes fields such as:

- title and cleaned title text
- image URL and image availability information
- subreddit, domain, author, score, and upvote ratio
- comment counts and timestamps
- two-way, three-way, and six-way classification labels

The comments file contains comment text, authorship information, parent relationships, submission IDs, and comment scores.

The raw dataset and downloaded image files are not stored in this repository. They must be obtained separately. The image downloader supports resumable downloads and stores images as `<submission_id>.jpg`; the current image collection is stored on an external drive.

## Planned modeling workflow

The project will compare three modeling settings:

### Text-only

The project compares TF-IDF + logistic regression with a DistilBERT sequence classifier that uses a frozen pretrained encoder and a trained classification head. Both use the cleaned post title (`clean_title`) and support the 2-way, 3-way, and 6-way labels.

### Image-only

Available images are transformed into model inputs. The baseline uses an ImageNet-pretrained ResNet-18 with a new classifier head. EfficientNet-B0 is the separate image model: it starts from ImageNet weights, fine-tunes its final feature blocks and classifier, and uses a lower learning rate for the backbone.

### Multimodal late fusion

The current late-fusion baseline combines the class probabilities from the trained DistilBERT and EfficientNet-B0 models for the same post IDs. It chooses the text/image weights on validation macro F1 and evaluates the selected combination on the test split. A feature-level fusion model that joins representations before classification may be explored later.

The planned feature-level model may combine text and image representations with selected metadata before classification:

```text
Post text ──> text encoder ─────┐
                                ├──> fusion network ──> classifier
Image ─────> image encoder ─────┤
                                │
Metadata ───────────────────────┘
```

The exact model configuration, label formulation, and hyperparameters will be finalized after the data exploration and preprocessing stages.

## Repository structure

```text
NNDL Project/
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/fakeddit/          # Locally stored source dataset; not committed
│   ├── processed/             # Generated cleaned datasets; not committed
│   └── splits/                # Optional generated split files; not committed
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── source/               # Notebook mirrors of the Python source files
│       ├── data/
│       └── models/
│
├── src/
│   ├── data/
│   │   ├── load_dataset.py
│   │   ├── preprocess_text.py
│   │   ├── preprocess_images.py
│   │   ├── preprocess_dataset.py
│   │   └── image_dataset.py    # PyTorch Dataset and DataLoader helpers
│   ├── models/
│   │   ├── text_baseline.py   # TF-IDF + logistic regression baseline
│   │   ├── image_baseline.py  # Frozen-backbone ResNet-18 image baseline
│   │   ├── efficientnet_image.py # Fine-tuned EfficientNet-B0 image model
│   │   ├── distilbert_text.py # Frozen DistilBERT encoder with trained title classifier
│   │   ├── late_fusion.py     # Validation-tuned text/image probability fusion
│   │   └── model_utils.py     # Shared metrics and plot helpers
│   ├── training/               # Future training scripts
│   ├── evaluation/            # Future metrics and comparisons
│   └── utils/                  # Shared utilities
│
├── app/ui/                    # Future demonstration interface
├── docs/                      # Project documentation and presentation material
├── experiments/               # Local experiment outputs; not committed by default
├── models/                    # Local checkpoints and final model files
└── results/                   # Local metrics, plots, and reports
```

## Current implementation

The current implementation:

- reads the official train, validation, and test TSV files
- normalizes missing values and text fields
- preserves the available two-way, three-way, and six-way labels
- standardizes timestamps and numeric metadata
- validates image URLs and supports resumable image downloading
- adds text-length and image-availability features
- streams the large comments file instead of loading it entirely into memory
- generates a compact comment summary keyed by submission ID
- writes processed CSV files for later analysis and modeling
- trains TF-IDF + logistic regression and a ResNet-18 image baseline
- trains a classification head over frozen DistilBERT and fine-tunes EfficientNet-B0, selecting checkpoints by validation macro F1
- applies early stopping and weight decay to neural models to help limit overfitting
- saves learning curves, test ROC curves, and test confusion-matrix plots

The notebooks provide code-based views of the dataset structure, label distributions, missing values, image references, comment coverage, and preprocessing outputs. Notebook mirrors of every file under `src/` are available under `notebooks/source/`; their CLI entry-point blocks are disabled so running all cells does not start downloads or model training automatically. The original `.py` files remain available for command-line execution. Neural models update weights on the official training split and use validation macro F1 for checkpoint selection and early stopping; the test split is evaluated after selecting the checkpoint. Class reweighting is optional and disabled by default. Accuracy, balanced accuracy, macro and weighted F1, ROC-AUC, per-class reports, and confusion matrices are also saved.

All model scripts accept `--data-fraction 0.2` to take a reproducible stratified 20% sample from **train, validation, and test**. `--sample-size` remains an optional cap on training rows only. Use a sampled test split for development; use the full split for final reported results.

To run the PyTorch image baseline on the external-drive image collection, use a small stratified smoke test first:

```powershell
& ".\.venv\Scripts\python.exe" ".\src\models\image_baseline.py" `
  --image-dir "E:\NNDL_Project_Data\Fakeddit\images" `
  --label-column 2_way_label `
  --data-fraction 0.2 `
  --sample-size 1000 `
  --epochs 1
```

For a full training run, remove `--sample-size 1000` and `--epochs 1`; the default is 5 epochs. Use `--class-weight balanced` when running the class-balanced comparison. The image baseline uses an ImageNet-pretrained ResNet-18, native PyTorch training, and a PyTorch `DataLoader`. It automatically selects CUDA when the installed PyTorch build can access an NVIDIA GPU; use `--device cuda` to request it explicitly or `--device cpu` to force CPU execution. The best validation macro-F1 checkpoint is restored before test evaluation; early stopping defaults to a patience of two epochs. Add `--data-fraction 0.2` for a stratified 20% development sample from every split.

Both image scripts create or reuse `data/processed/image_manifest.json`, which indexes non-empty JPG filenames once without decoding image pixels. They also share the same stratified sampling helper; with the same label column, image manifest, random seed, `--data-fraction`, and `--sample-size`, ResNet and EfficientNet select the same post IDs. Their metrics include a selected-ID hash to verify this. The first run scans the image directory names; later runs load the cached index. After adding more downloaded images, pass `--refresh-image-manifest` once to rebuild it. The scripts then select the requested fraction before the DataLoader decodes images. Successfully decoded counts can still differ if image reads fail during a run.

The PyTorch CUDA wheel index is included in `requirements.txt` for compatible NVIDIA systems. Install project dependencies with `pip install -r requirements.txt`. If your environment already has a CPU-only PyTorch build, replace it with the CUDA build using the official CUDA 12.8 wheel index:

```powershell
pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

PyTorch will use CUDA only when a compatible NVIDIA GPU and driver are available. For a CUDA setup on a cloud GPU such as Colab, use `--device auto` or `--device cuda`. See the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) for other supported CUDA builds.

## Setup

Python 3.12 or newer is recommended for the pinned dependencies.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\\.venv\\Scripts\\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running preprocessing

After placing the raw Fakeddit files in `data/raw/fakeddit/`, run the main orchestration script from the project root:

```bash
python src/data/preprocess_dataset.py
```

This script coordinates text and image-reference preprocessing and creates outputs in `data/processed/`. The individual modules `preprocess_text.py` and `preprocess_images.py` are reusable components; they do not normally need to be run separately.

Validate the generated files after preprocessing:

```bash
python src/data/validate_processed_data.py
```

The validation step checks that the processed files exist, contain the expected columns, have unique non-overlapping submission IDs, preserve labels, use valid image flags, and contain comment summaries that link back to the official splits.

## Exploring the data

Start JupyterLab from the project root:

```bash
jupyter lab
```

Then open:

1. `notebooks/01_dataset_exploration.ipynb` for dataset statistics and quality checks.
2. `notebooks/02_data_preprocessing.ipynb` for preprocessing behavior and output inspection.

The notebooks expect the raw dataset and, where applicable, the generated processed files to exist in the paths described above.

## Text-only baseline

The first modeling baseline uses normalized post titles with a TF-IDF unigram/bigram representation and logistic regression. It trains on the official training split and reports validation and test performance for the 2-way, 3-way, and 6-way label formulations.

The default baseline is unweighted and includes a majority-class reference in the saved metrics. An optional balanced-class comparison can be run with `--class-weight balanced`.

Run a quick smoke test on a limited training sample:

```bash
python src/models/text_baseline.py --sample-size 5000 --max-features 20000
```

Run the baseline using the full training split:

```bash
python src/models/text_baseline.py
```

For a reproducible stratified development run using 20% of each split, add `--data-fraction 0.2`. This samples train, validation, and test; `--sample-size` only caps the training rows.

The command above trains all three label formulations. To run only one formulation, specify it explicitly:

```bash
python src/models/text_baseline.py --label-column 3_way_label
```

For example, to test class weighting on the 6-way formulation:

```bash
python src/models/text_baseline.py --label-column 6_way_label --class-weight balanced
```

Metrics are written to `results/metrics/` and the serialized pipeline is written to `models/final/`. These generated artifacts are intentionally excluded from Git.

## DistilBERT text model

The DistilBERT model uses pretrained `distilbert-base-uncased` as a frozen text encoder and trains only its task-specific classification head (`pre_classifier` and `classifier`) on `clean_title`. Dynamic padding, a maximum token length of 128, AdamW weight decay, learning-rate warmup, gradient clipping, and validation-based early stopping are used. It restores the checkpoint with the best validation macro F1 before evaluating the test split. All three label columns are trained by default. Use `--data-fraction 0.2` to sample each official split for a smaller development run.

Run a small sample first:

```powershell
python src/models/distilbert_text.py --label-column 2_way_label --sample-size 5000 --epochs 2
```

Run all three label tasks:

```powershell
python src/models/distilbert_text.py
```

## EfficientNet-B0 image model

EfficientNet-B0 uses ImageNet-pretrained weights. Its early feature blocks stay frozen while the final two feature blocks and classifier are trained. The backbone uses a lower learning rate than the classifier; weight decay, gradient clipping, and validation-based early stopping help limit overfitting. Images use the shared PyTorch `Dataset` and `DataLoader` plus the pretrained weights' transform. The image scripts cache a manifest of non-empty JPG filenames at `data/processed/image_manifest.json`; this indexes names without decoding image pixels. Pass `--refresh-image-manifest` after downloading more images.

Run a small sample first:

```powershell
python src/models/efficientnet_image.py --image-dir "E:\NNDL_Project_Data\Fakeddit\images" --label-column 2_way_label --data-fraction 0.2 --epochs 2
```

Run all three label tasks:

```powershell
python src/models/efficientnet_image.py --image-dir "E:\NNDL_Project_Data\Fakeddit\images"
```

## Late fusion: DistilBERT + EfficientNet-B0

The late-fusion script reuses the saved DistilBERT and EfficientNet checkpoints. For each post ID with both a title and an available image, it obtains both models' class probabilities, then selects the text/image blend on the validation split by macro F1. It applies that fixed blend to the test split and reports the text-only, image-only, and fused metrics side by side. It does not retrain either model.

Run both the 2-way and 3-way tasks (the corresponding DistilBERT and EfficientNet checkpoints must exist first):

```powershell
& ".\.venv\Scripts\python.exe" ".\src\models\late_fusion.py" `
  --label-column all `
  --image-dir "E:\NNDL_Project_Data\Fakeddit\images" `
  --data-fraction 0.2 `
  --num-workers 2 `
  --device auto
```

This development command uses the same deterministic, stratified 20% of the paired validation and test posts for both modalities. Remove `--data-fraction 0.2` to evaluate the full paired splits for final results. The script saves combined metrics to `results/metrics/late_fusion_*.json`, per-post probabilities to `results/predictions/late_fusion/`, and fused evaluation plots under `results/plots/`. It ignores posts whose image file is missing, unreadable, or unusually large; all text and image predictions remain aligned by submission ID.

## Metrics and plots

All three neural models default to 5 epochs, with early stopping able to stop sooner when validation macro F1 stops improving. During execution, `tqdm` progress bars show dataset/split loading, image indexing, and batch progress for training, validation, and testing, including running loss. Neural-model learning curves show training and validation loss plus validation accuracy and macro F1 by epoch. Every classifier saves one-vs-rest ROC curves and a confusion-matrix heatmap from the final test evaluation. The TF-IDF model saves test ROC and confusion plots; it has no epoch loss curve because logistic regression is fit as a single scikit-learn estimator rather than trained through the project's epoch loop.

Plots are written under `results/plots/`, metrics under `results/metrics/`, and checkpoints under `models/final/`. JSON metrics include accuracy, balanced accuracy, macro and weighted F1, ROC-AUC, classification reports, confusion matrices, training history where applicable, and artifact paths. Generated artifacts remain local and are excluded from Git.

## Evaluation plan

Model comparisons use the official train, validation, and test splits. Evaluation includes:

- accuracy
- precision, recall, and F1-score
- macro and weighted averages for imbalanced labels
- one-vs-rest ROC curves and macro ROC-AUC
- confusion matrices
- per-class performance
- comparison of text-only, image-only, and multimodal systems

Potential duplicate or near-duplicate content across splits will also be examined so that reported results are interpreted carefully.

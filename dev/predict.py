"""
Run inference on cached test features and print confusion matrix and accuracy.
Uses the feature cache produced by feature_extractor.py (e.g. cache/test/features_1.pt).
No CLI arguments: edit the config at the bottom of main() to change paths.
"""

from pathlib import Path
from typing import Optional, Tuple

import torch

from classification_head import CLASS_NAMES, GarbageClassifier
from feature_extractor import load_feature_cache

DEFAULT_MODEL_PATH = Path("models/garbage_head_1.pt")
DEFAULT_CACHE_PATH = Path("cache/test/features_1.pt")

def predict(
    model_path: Path = DEFAULT_MODEL_PATH,
    cache_path: Path = DEFAULT_CACHE_PATH,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Load cached features from cache_path, load classifier from model_path,
    run predictions, and optionally print confusion matrix and accuracy.
    Returns (y_pred, y_true) so you can use the results (e.g. at end of training).
    Example:
        y_pred, y_true = predict(Path("models/garbage_head_1.pt"), Path("cache/test/features_1.pt"))
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not cache_path.exists():
        raise FileNotFoundError(
            f"Feature cache not found: {cache_path}. "
            "Run feature_extractor.py with this path."
        )
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. "
            "Train first with pipeline_clean.py."
        )

    if verbose:
        print("Loading cached features...", flush=True)
    vision_emb, text_emb, labels_true, vision_dim, text_dim = load_feature_cache(
        cache_path,
        device=device,
    )

    if verbose:
        print("Loading classifier...", flush=True)
    
    classifier = GarbageClassifier.load(model_path, device=device)

    if verbose:
        print("Running predictions...", flush=True)
    y_pred = classifier.predict(vision_emb, text_emb, return_class_names=False)
    y_true = labels_true

    if verbose:
        num_classes = len(CLASS_NAMES)
        cm = confusion_matrix(y_true, y_pred, num_classes)
        print_confusion_matrix(cm, CLASS_NAMES)
        #simple percentage calculation
        correct = (y_true == y_pred).sum().item()
        total = len(y_true)
        acc = correct / total * 100.0
        print(f"Accuracy: {correct}/{total} ({acc:.2f}%)", flush=True)

    #return predicted and true labels
    return y_pred, y_true

#create a matrix where rows is actual category of garbage, columns are what the model preicted and diagonal is the correct predictions and the rest are errors
def confusion_matrix(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Compute confusion matrix: rows = true, cols = pred. cm[i,j] = count(true=i, pred=j)."""
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[t, p] += 1
    return cm


def print_confusion_matrix(cm: torch.Tensor, labels: list) -> None:
    """Print confusion matrix with class names."""
    col_width = max(max(len(s) for s in labels), 6)
    print("\nConfusion matrix (rows = true, columns = predicted):\n")
    print(" " * (col_width + 1) + " ".join(f"{l:>{col_width}}" for l in labels))
    print(" " * (col_width + 1) + " ".join("-" * col_width for _ in labels))
    for i, row_label in enumerate(labels):
        row = cm[i].tolist()
        print(f"{row_label:>{col_width}} " + " ".join(f"{v:>{col_width}}" for v in row))
    print()


def main() -> None:
    # Config: no CLI args; change these if needed.
    model_path = Path("models/garbage_head_1.pt")
    cache_path = Path("cache/test/features_1.pt")

    predict(model_path, cache_path)


if __name__ == "__main__":
    main()

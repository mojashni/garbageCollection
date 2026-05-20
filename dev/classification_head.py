# This file is 1 of 4 components completed for the garbage collection project.
# It is created by 1 of the members and should be able to be easily used by other members.
# The file creates a class that trains a classification model and predicts the class of a new image.
# The class is designed for use in a pipeline and easy integration with other components.
#
# The model takes in raw vectors from something like ResNet50 and a text model like BERT,
# and outputs one of 4 classes: 'blue', 'green', 'black', 'other'.
# Because the initial models are not yet created or fully confirmed, the class supports
# dynamic input dimensions (vision_dim, text_dim) so it works with any upstream embeddings.
#
# The pipeline is responsible for loading images, running them through the vision/text models,
# and passing the resulting vectors to this classification head.

from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
 
from feature_extractor import load_feature_cache
from extra_modules import FeatureProjectionModule

# -----------------------------------------------------------------------------
# Constants for pipeline integration
# -----------------------------------------------------------------------------

CLASS_NAMES: List[str] = ["blue", "green", "black", "other"]
NUM_CLASSES: int = len(CLASS_NAMES)


def _to_tensor(
    x: Union[torch.Tensor, List, "np.ndarray"],
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Convert array-like or tensor to tensor on the right device."""
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x, dtype=dtype or torch.float32)
    else:
        if dtype is not None:
            x = x.to(dtype)
    if device is not None:
        x = x.to(device)
    return x


# -----------------------------------------------------------------------------
# Learning rate schedule: pluggable per epoch (epoch -> lr)
# -----------------------------------------------------------------------------

LRSchedule = Callable[[int], float]


def make_cosine_lr_schedule(
    epochs: int,
    lr: float,
    warmup_epochs: Optional[int] = None,
    eta_min: float = 1e-6,
) -> LRSchedule:
    """
    Return a learning-rate callable: cosine decay with linear warmup.
    Use as lr_schedule in fit() for the default behavior, or as a reference
    for custom schedules (e.g. constant, step decay, one-cycle).
    """
    import math
    if warmup_epochs is None:
        warmup_epochs = min(2, max(1, epochs // 10))

    def schedule(epoch: int) -> float:
        if epoch < warmup_epochs:
            return lr * (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return eta_min + (lr - eta_min) * 0.5 * (1 + math.cos(math.pi * progress))

    return schedule


# -----------------------------------------------------------------------------
# PyTorch module: configurable MLP on top of concatenated vision + text vectors
# -----------------------------------------------------------------------------

class ClassificationHeadModule(nn.Module):
    """
    MLP that takes vision and text embedding vectors, optionally projects them
    to a shared dimension, concatenates, and outputs class logits.
    """

    def __init__(
        self,
        vision_dim: int,
        text_dim: int,
        num_classes: int = NUM_CLASSES,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.2,
        projection_dim: Optional[int] = None,
        resnet_finetuning: bool = False,
    ):
        super().__init__()
        self.resnet_finetuning = resnet_finetuning
        self.vision_dim = vision_dim
        self.text_dim = text_dim
        self.num_classes = num_classes
        self.projection_dim = projection_dim

        hidden_dims = hidden_dims or [1024, 512, 256, 128]

        if projection_dim is not None:
            self.projection = FeatureProjectionModule(
                vision_dim=vision_dim,
                text_dim=text_dim,
                projection_dim=projection_dim,
            )
            input_dim = 2 * projection_dim

        else:
            self.projection = None
            input_dim = vision_dim + text_dim


        layers: List[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        print(f"created classification head module with input dim: {input_dim} and output dim: {num_classes} and hidden dims: {hidden_dims} and layers: {layers}")
        print(f"vision_dim: {vision_dim}, text_dim: {text_dim}, projection_dim: {projection_dim}")
        self.mlp = nn.Sequential(*layers)


    #takes visual features and text features and puts them together to create a multimodel vector
    def forward(self, vision_vec: torch.Tensor, text_vec: torch.Tensor) -> torch.Tensor:
        """
        Args:
            vision_vec: (batch, vision_dim)
            text_vec: (batch, text_dim)
        Returns:
            logits: (batch, num_classes)
        """


        if self.projection is not None:
            z_img, z_txt = self.projection(vision_vec, text_vec)
        else:
            z_img, z_txt = vision_vec, text_vec

        x = torch.cat([z_img, z_txt], dim=-1)


        return self.mlp(x)


# -----------------------------------------------------------------------------
# High-level classifier: train, predict, save/load for pipeline use
# -----------------------------------------------------------------------------


class GarbageClassifier:
    """
    High-level classifier for the garbage collection pipeline.
    Accepts vision and text embedding dimensions at construction so it works
    even before upstream models (ResNet, BERT, etc.) are finalized.

    Usage:
        # Build for your ResNet50 + BERT output sizes (e.g. from feature_extractor / image_model / text_model)
        clf = GarbageClassifier(vision_dim=2048, text_dim=768)

        # Train from feature caches (from feature_extractor.py). Pass val_cache for validation.
        clf.fit("cache/train/features_1.pt", val_cache="cache/val/features_1.pt", epochs=10)

        # Convert pipeline feature vectors to model inputs (optional; predict/proba do this internally)
        v, t = clf.prepare_features(vision_emb, text_emb)

        # Predict (single or batch)
        preds = clf.predict(vision_emb, text_emb)
        probs = clf.predict_proba(vision_emb, text_emb)

        # Save / load for the pipeline
        clf.save("models/head.pt")
        clf = GarbageClassifier.load("models/head.pt")
    """

    def __init__(
        self,
        vision_dim: int,
        text_dim: int,
        num_classes: int = NUM_CLASSES,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.2,
        projection_dim: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.vision_dim = vision_dim
        self.text_dim = text_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims or [512, 256]
        self.dropout = dropout
        self.projection_dim = projection_dim
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")) #auto checks for cuda or gpu, it none is found it runs on cpu
        self._model = ClassificationHeadModule(
            vision_dim=vision_dim,
            text_dim=text_dim,
            num_classes=num_classes,
            hidden_dims=self.hidden_dims,
            dropout=dropout,
            projection_dim=projection_dim,
        ).to(self.device)
        self._class_names = CLASS_NAMES[:num_classes]

    def prepare_features(
        self,
        vision_vec: Union[torch.Tensor, List, "np.ndarray"],
        text_vec: Union[torch.Tensor, List, "np.ndarray"],
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        return self._prepare_feature_batch(vision_vec, text_vec)

    def _prepare_feature_batch(
        self,
        vision_vec: Union[torch.Tensor, List, "np.ndarray"],
        text_vec: Union[torch.Tensor, List, "np.ndarray"],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Internal: to tensor, to device, ensure (N, dim)."""
        v = _to_tensor(vision_vec, device=self.device)
        t = _to_tensor(text_vec, device=self.device)
        if v.dim() == 1:
            v = v.unsqueeze(0)
        if t.dim() == 1:
            t = t.unsqueeze(0)
        return v, t

    def fit(
        self,
        train_cache: Union[str, Path],
        val_cache: Optional[Union[str, Path]] = None,
        *,
        epochs: int = 20,
        batch_size: int = 32,
        lr: float = 1e-3,
        verbose: bool = True,
        label_smoothing: float = 0.1,
        weight_decay: float = 1e-4,
        lr_schedule: Optional[LRSchedule] = None,
        verbose_load: bool = True,
    ) -> "GarbageClassifier":
        """
        Train the classification head from feature caches (from feature_extractor.py).

        Args:
            train_cache: Path to train feature cache (vision, text, labels).
            val_cache: Optional path to validation feature cache. If given, validation
                loss is computed each epoch; no validation split is used.
            epochs: Number of training epochs.
            batch_size: Minibatch size.
            lr: Learning rate.
            verbose: Whether to print loss each epoch.
            label_smoothing: CrossEntropyLoss label smoothing (default 0.1).
            weight_decay: Adam weight decay (default 1e-4).
            lr_schedule: Optional callable(epoch) -> lr. If None, uses cosine decay
                with warmup. Use make_cosine_lr_schedule() or a custom callable.
            verbose_load: Whether to print when loading caches.

        Returns:
            self.
        """
        train_cache = Path(train_cache)
        if verbose_load:
            print("Loading train cache...", flush=True)
        vision_vec, text_vec, labels, cache_vision_dim, cache_text_dim = load_feature_cache(
            train_cache, device=self.device
        )

        cache_vision_dim = int(cache_vision_dim)
        cache_text_dim = int(cache_text_dim)
        print(f"cache_vision_dim: {cache_vision_dim}, cache_text_dim: {cache_text_dim}")
        print(f"self.vision_dim: {self.vision_dim}, self.text_dim: {self.text_dim}")

        if cache_vision_dim != self.vision_dim or cache_text_dim != self.text_dim: #safety check
            raise ValueError(
                f"Cache dims (vision={cache_vision_dim}, text={cache_text_dim}) do not match "
                f"classifier (vision={self.vision_dim}, text={self.text_dim})."
            )
        vision_vec, text_vec = self._prepare_feature_batch(vision_vec, text_vec)
        y = _to_tensor(labels, dtype=torch.long, device=self.device)
        if y.dim() == 0:
            y = y.unsqueeze(0)
        assert vision_vec.size(0) == text_vec.size(0) == y.size(0)

        dataset = TensorDataset(vision_vec, text_vec, y)
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        val_loader = None
        if val_cache is not None:
            val_cache = Path(val_cache)
            if val_cache.exists():
                if verbose_load:
                    print("Loading val cache...", flush=True)
                vision_val, text_val, labels_val = load_feature_cache(
                    val_cache, device=self.device
                )[:3]
                vision_val, text_val = self._prepare_feature_batch(vision_val, text_val)
                y_val = _to_tensor(labels_val, dtype=torch.long, device=self.device)
                if y_val.dim() == 0:
                    y_val = y_val.unsqueeze(0)
                assert vision_val.size(0) == text_val.size(0) == y_val.size(0)
                val_dataset = TensorDataset(vision_val, text_val, y_val)
                val_loader = DataLoader(val_dataset, batch_size=batch_size)

        lr_schedule_fn = lr_schedule if lr_schedule is not None else make_cosine_lr_schedule(
            epochs=epochs, lr=lr, eta_min=1e-6
        )

        self._model.train()
        optimizer = torch.optim.Adam(self._model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        for epoch in range(epochs):
            current_lr = lr_schedule_fn(epoch)
            for g in optimizer.param_groups:
                g["lr"] = current_lr
            total_loss = 0.0
            for v, t, lbl in train_loader:
                optimizer.zero_grad()
                logits = self._model(v, t)
                loss = criterion(logits, lbl)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            avg_loss = total_loss / len(train_loader)
            if verbose:
                msg = f"Epoch {epoch + 1}/{epochs}  train_loss={avg_loss:.4f}"

                if val_loader is not None:
                    self._model.eval()
                    val_loss = 0.0
                    with torch.no_grad():
                        for v, t, lbl in val_loader:
                            logits = self._model(v, t)
                            val_loss += criterion(logits, lbl).item()
                    val_loss /= len(val_loader)
                    msg += f"  val_loss={val_loss:.4f}"
                    self._model.train()
                print(msg)
        return self

    @torch.no_grad()
    def predict_proba(
        self,
        vision_vec: Union[torch.Tensor, List, "np.ndarray"],
        text_vec: Union[torch.Tensor, List, "np.ndarray"],
    ) -> torch.Tensor:
        """
        Predict class probabilities. Returns (N, num_classes) float tensor.
        """
        self._model.eval()
        v, t = self._prepare_feature_batch(vision_vec, text_vec)
        logits = self._model(v, t)
        return torch.softmax(logits, dim=-1)

    @torch.no_grad()
    #returns integer 0,1,2,3 for false and true for blue, green, black, other
    def predict(
        self,
        vision_vec: Union[torch.Tensor, List, "np.ndarray"],
        text_vec: Union[torch.Tensor, List, "np.ndarray"],
        return_class_names: bool = False,
    ) -> Union[torch.Tensor, List[str]]:
        """
        Predict class indices (or names) for the given embeddings.

        Args:
            vision_vec: (N, vision_dim) or (vision_dim,) from vision model.
            text_vec: (N, text_dim) or (text_dim,) from text model.
            return_class_names: If True, return list of class name strings.

        Returns:
            Class indices (batch,) or list of class names if return_class_names.
        """
        probs = self.predict_proba(vision_vec, text_vec)
        indices = probs.argmax(dim=-1)
        if return_class_names:
            names = [self._class_names[i] for i in indices.cpu().tolist()]
            return names if indices.dim() > 0 or indices.numel() > 1 else names[0]
        return indices

    def save(self, path: Union[str, Path]) -> None:
        """Save model and config so it can be loaded with GarbageClassifier.load()."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "model_state_dict": self._model.state_dict(),
            "vision_dim": self.vision_dim,
            "text_dim": self.text_dim,
            "num_classes": self.num_classes,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "projection_dim": self.projection_dim
        }
        torch.save(state, path)

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        device: Optional[Union[str, torch.device]] = None,
    ) -> "GarbageClassifier":
        """
        Load a trained classifier from disk. Input dims are read from the checkpoint.
        """
        path = Path(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        inst = cls(
            vision_dim=state["vision_dim"],
            text_dim=state["text_dim"],
            num_classes=state["num_classes"],
            hidden_dims=state.get("hidden_dims"),
            dropout=state.get("dropout", 0.2),
            projection_dim=state.get("projection_dim"),
            device=device,
        )
        inst._model.load_state_dict(state["model_state_dict"])
        inst._model.to(inst.device)
        return inst

    @property
    def class_names(self) -> List[str]:
        """Ordered list of class names (e.g. for mapping indices to labels)."""
        return list(self._class_names)


# Optional: numpy type hint without requiring numpy at runtime for the class
try:
    import numpy as np
except ImportError:
    np = None  # type: ignore


def example_usage() -> None:
    """
    Example for pipeline designers: fit from cache, then predict (batch once, load once).
    """
    from pathlib import Path

    train_cache = Path("cache/train/features_1.pt")
    val_cache = Path("cache/val/features_1.pt")
    if not train_cache.exists():
        print("Run feature_extractor.py first to build cache.", flush=True)
        return

    # Dims must match the cache (e.g. from image_model.VISION_DIM, text_model.TEXT_DIM).
    from image_model import VISION_DIM
    from text_model import TEXT_DIM

    clf = GarbageClassifier(vision_dim=VISION_DIM, text_dim=TEXT_DIM)
    clf.fit(
        train_cache,
        val_cache=val_cache if val_cache.exists() else None,
        epochs=5,
        batch_size=16,
        verbose=True,
    )
    clf.save("models/garbage_head.pt")

    clf = GarbageClassifier.load("models/garbage_head.pt")
    v_emb = torch.randn(8, clf.vision_dim)
    t_emb = torch.randn(8, clf.text_dim)
    class_names = clf.predict(v_emb, t_emb, return_class_names=True)
    assert clf.class_names == CLASS_NAMES
    print("Example predictions:", class_names)


if __name__ == "__main__":
    example_usage()
"""
Extract vision and text feature vectors from the dataset and save them to disk.
Run this once; then pipeline_clean.py loads the cache and trains the head without
re-running the image or text models. Built to use the GPU fully (e.g. RTX 5090).
No CLI arguments: edit the config at the bottom of main() if needed.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from image_model import (
    VISION_DIM,
    get_default_transform,
    ImageFeatureExtractor,
)
from text_model import TEXT_DIM, TextFeatureExtractor


# Cache file format: same keys as pipeline.py so pipeline_clean can load it.
CACHE_KEY_VISION = "vision"
CACHE_KEY_TEXT = "text"
CACHE_KEY_LABELS = "labels"
CACHE_KEY_VISION_DIM = "vision_dim"
CACHE_KEY_TEXT_DIM = "text_dim"


# -----------------------------------------------------------------------------
# Dataset: load image paths and return (image_tensor, text_string, label)
# -----------------------------------------------------------------------------


def load_image_resized_256(path: Path) -> torch.Tensor:
    """Load image and resize to 256x256 only. Returns (3, 256, 256) float32 in [0, 1]."""
    try:
        from torchvision.io import read_image
        from torchvision.transforms.functional import resize
        x = read_image(str(path))
        if x.shape[0] == 1:
            x = x.repeat(3, 1, 1)
        elif x.shape[0] == 4:
            x = x[:3]
        x = x.float() / 255.0
        x = resize(x, [256, 256])
        return x
    except Exception:
        from PIL import Image
        from torchvision.transforms.functional import resize, to_tensor
        img = Image.open(path).convert("RGB")
        x = to_tensor(img)
        x = resize(x, [256, 256])
        return x


def _default_transform_fast_tensor(path: Path) -> torch.Tensor:
    """Load with torchvision.io and apply same as get_default_transform (faster decode)."""
    from torchvision.io import read_image
    from torchvision.transforms.functional import center_crop, normalize, resize
    x = read_image(str(path))
    if x.shape[0] == 1:
        x = x.repeat(3, 1, 1)
    elif x.shape[0] == 4:
        x = x[:3]
    x = x.float() / 255.0
    x = resize(x, [256, 256])
    x = center_crop(x, [224, 224])
    x = normalize(x, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    return x


class ImageTextDataset(Dataset):
    """Dataset that loads images from paths and returns (image_tensor, text, label)."""

    def __init__(
        self,
        image_paths: List[Path],
        texts: List[str],
        labels: List[int],
        transform=None,
        use_fast_decode: bool = False,
    ):
        self.image_paths = list(image_paths)
        self.texts = list(texts)
        self.labels = labels
        self.transform = transform or get_default_transform()
        self.use_fast_decode = use_fast_decode

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, int]:
        path = self.image_paths[idx]
        if self.use_fast_decode:
            try:
                image_tensor = _default_transform_fast_tensor(path)
            except Exception:
                from PIL import Image
                img = Image.open(path).convert("RGB")
                image_tensor = self.transform(img)
        else:
            from PIL import Image
            img = Image.open(path).convert("RGB")
            image_tensor = self.transform(img)
        text = self.texts[idx]
        label = self.labels[idx]
        return image_tensor, text, label


def _collate_fn(batch):
    """Stack images and labels; keep texts as a list."""
    imgs = torch.stack([b[0] for b in batch])
    texts = [b[1] for b in batch]
    labels = torch.tensor([b[2] for b in batch], dtype=torch.long)
    return imgs, texts, labels


# -----------------------------------------------------------------------------
# Extract vision features in batches (GPU-heavy)
# -----------------------------------------------------------------------------


def extract_vision_features(
    image_paths: List[Path],
    texts: List[str],
    labels: List[int],
    device: torch.device,
    batch_size: int = 1,
    num_workers: int = 16,
    verbose: bool = True,
    prefetch_factor: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Run all images through the image model and return (vision_emb, labels).
    Labels are returned in the same order for later stacking with text features.
    Uses prefetch and persistent workers so the GPU is not starved waiting on CPU.
    """
    dataset = ImageTextDataset(image_paths, texts, labels, use_fast_decode=True)
    use_cuda = device.type == "cuda"
    loader_kw: dict = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": use_cuda,
        "collate_fn": _collate_fn,
    }
    if num_workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = prefetch_factor if prefetch_factor is not None else 4
    loader = DataLoader(dataset, **loader_kw)
    pfactor = loader_kw.get("prefetch_factor", "default")
    print(f"\n ========= Extracting vision features batch_size={batch_size} num_workers={num_workers} prefetch_factor={pfactor} ==========")
    print(f"path of image 1: {image_paths[0]} with {len(image_paths)} total images")
    extractor = ImageFeatureExtractor(device=device)
    extractor.model.eval()

    vision_list = []
    label_list = []
    num_batches = len(loader)

    for batch_idx, (imgs, _, lbl) in enumerate(loader, 1):
        if verbose and num_batches > 1:
            print(f"  Vision batch {batch_idx}/{num_batches}", flush=True)
        imgs = imgs.to(device, non_blocking=True)
        lbl = lbl.to(device, non_blocking=True)
        with torch.no_grad():
            vision_emb = extractor.forward_batch(imgs, grad=False)
        vision_list.append(vision_emb)
        label_list.append(lbl)
        print(f"length of labels: {len(lbl)}")

    vision_all = torch.cat(vision_list, dim=0)
    labels_all = torch.cat(label_list, dim=0)
    print(f"leng of labels: {len(labels_all)}")
    return vision_all, labels_all


# -----------------------------------------------------------------------------
# Extract text features in batches (GPU-heavy)
# -----------------------------------------------------------------------------


def extract_text_features(
    texts: List[str],
    device: torch.device,
    batch_size: int = 128,
    verbose: bool = True,
) -> torch.Tensor:
    """
    Run all text strings through the text model and return (N, text_dim) tensor.
    """
    print(f"\n ========= Extracting text features with batch_size={batch_size} ==========")
    print(f"number of text: {len(texts)} total texts")
    print(f"text of text 1: {texts[0]}")

    extractor = TextFeatureExtractor(device=device)
    extractor.model.eval()

    text_list = []
    num_batches = (len(texts) + batch_size - 1) // batch_size


    for i in range(0, len(texts), batch_size):
        batch_idx = i // batch_size + 1
        if verbose and num_batches > 1 and batch_idx % 10 == 0:
            print(f"  Text batch {batch_idx}/{num_batches}", flush=True)
        batch_texts = texts[i : i + batch_size]
        with torch.no_grad():
            text_emb = extractor.extract_batch(batch_texts)
        if text_emb.device != device:
            text_emb = text_emb.to(device, non_blocking=True)
        text_list.append(text_emb)

    text_all = torch.cat(text_list, dim=0)
    return text_all


# -----------------------------------------------------------------------------
# Save cache to disk (same format as pipeline.py)
# -----------------------------------------------------------------------------


def save_feature_cache(
    path: Path,
    vision_emb: torch.Tensor,
    text_emb: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    """Write vision, text, and labels to a single file for pipeline_clean."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        CACHE_KEY_VISION: vision_emb.cpu(),
        CACHE_KEY_TEXT: text_emb.cpu(),
        CACHE_KEY_LABELS: labels.cpu(),
        CACHE_KEY_VISION_DIM: VISION_DIM,
        CACHE_KEY_TEXT_DIM: TEXT_DIM,
    }
    torch.save(state, path)


def load_feature_cache(
    path: Path,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """
    Load cached feature vectors and labels. Returns (vision_emb, text_emb, labels, vision_dim, text_dim).
    Tensors are on CPU by default; pass device to move them (e.g. for training).
    """
    path = Path(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    vision = state[CACHE_KEY_VISION]
    text = state[CACHE_KEY_TEXT]
    labels = state[CACHE_KEY_LABELS]
    vision_dim = int(state[CACHE_KEY_VISION_DIM])
    text_dim = int(state[CACHE_KEY_TEXT_DIM])
    if device is not None:
        vision = vision.to(device, non_blocking=True)
        text = text.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
    return vision, text, labels, vision_dim, text_dim


# -----------------------------------------------------------------------------
# Load data from folder layout (same as main.py)
# -----------------------------------------------------------------------------


def load_data_from_folders(
    data_root: Path,
    train_subdir: str,
) -> Tuple[List[Path], List[str], List[int]]:
    """
    Discover images from data_root/train_subdir/{Blue,Green,Black,TTR}/*.png.
    Returns (image_paths, texts, labels). Text = filename stem with underscores as spaces.
    """
    print(f"\n ========= Loading data from folders {train_subdir} ==========")
    print(f"data root: {data_root}")

    import re
    train_path = data_root / train_subdir
    if not train_path.is_dir():
        raise FileNotFoundError(
            f"Training data not found: {train_path}. "
            "Expected subdirs Blue, Green, Black, TTR with images."
        )

    folder_to_class = {"blue": 0, "green": 1, "black": 2, "ttr": 3}
    valid_ext = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    def stem_to_text(stem):
        s = stem.replace("_", " ").strip()
        s = re.sub(r"\d+", "", s)
        s = re.sub(r"  +", " ", s).strip()
        return s

    image_paths = []
    texts = []
    labels = []

    for class_dir in train_path.iterdir():
        if not class_dir.is_dir():
            continue
        key = class_dir.name.lower()
        if key not in folder_to_class:
            continue
        class_idx = folder_to_class[key]
        for path in class_dir.iterdir():
            if path.is_file() and path.suffix.lower() in valid_ext:
                image_paths.append(path)
                text = stem_to_text(path.stem) or class_dir.name
                texts.append(text)
                labels.append(class_idx)

    return image_paths, texts, labels


# -----------------------------------------------------------------------------
# Extract: load data for a given subdir, extract features, save to cache_path
# -----------------------------------------------------------------------------


def extract(
    subdir: str,
    cache_path: Path,
    data_root: Optional[Path] = None,
    vision_batch_size: int = 256,
    text_batch_size: int = 128,
    num_workers: int = 16,
    verbose: bool = True,
    prefetch_factor: Optional[int] = None,
) -> None:
    """
    Load data from data_root/subdir, extract vision and text features, save to cache_path.
    Use this for train, val, or test by passing the appropriate subdir and cache path.
    Example:
        extract("CVPR_2024_dataset_Train", Path("cache/features_train.pt"))
        extract("CVPR_2024_dataset_Val", Path("cache/features_val.pt"))
        extract("CVPR_2024_dataset_Test", Path("cache/features_test.pt"))
    """
    if data_root is None:
        data_root = Path("garbage_data")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    if verbose:
        print(f"Loading data from {data_root / subdir}...", flush=True)
    image_paths, texts, labels = load_data_from_folders(data_root, subdir)
    if not image_paths:
        raise ValueError(f"No images found under {data_root / subdir}")

    n = len(image_paths)
    if verbose:
        print(f"Found {n} samples. Extracting vision features (batch_size={vision_batch_size})...", flush=True)
    vision_emb, labels_tensor = extract_vision_features(
        image_paths,
        texts,
        labels,
        device=device,
        batch_size=vision_batch_size,
        num_workers=num_workers,
        verbose=verbose,
        prefetch_factor=prefetch_factor,
    )

    if verbose:
        print(f"Extracting text features (batch_size={text_batch_size})...", flush=True)
    text_emb = extract_text_features(
        texts,
        device=device,
        batch_size=text_batch_size,
        verbose=verbose,
    )

    cache_path = Path(cache_path)
    if verbose:
        print(f"Saving cache to {cache_path}...", flush=True)
    save_feature_cache(cache_path, vision_emb, text_emb, labels_tensor)
    if verbose:
        print("Done.", flush=True)


# -----------------------------------------------------------------------------
# Main: extract train (and optionally val/test) with default paths
# -----------------------------------------------------------------------------


def main() -> None:
    # Config: no CLI args; change these if needed.
    data_root = Path("garbage_data")
    train_subdir = "CVPR_2024_dataset_Val"
    train_cache = Path("cache/val/features_1.pt")

    # GPU: use large batches to fill a 5090 (24–32GB). More workers + prefetch keep GPU fed.
    vision_batch_size = 1
    text_batch_size = 128
    num_workers = 16

    extract(
        train_subdir,
        train_cache,
        data_root=data_root,
        vision_batch_size=vision_batch_size,
        text_batch_size=text_batch_size,
        num_workers=num_workers,
        verbose=True,
    )

    # Uncomment to also extract val and test:
    # extract("CVPR_2024_dataset_Val", Path("cache/features_val.pt"), data_root=data_root,
    #         vision_batch_size=vision_batch_size, text_batch_size=text_batch_size, num_workers=num_workers)
    # extract("CVPR_2024_dataset_Test", Path("cache/features_test.pt"), data_root=data_root,
    #         vision_batch_size=vision_batch_size, text_batch_size=text_batch_size, num_workers=num_workers)


if __name__ == "__main__":
    main()

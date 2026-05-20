"""
Clean training pipeline: train the classification head from feature caches.
Uses the cache produced by feature_extractor.py. No CLI arguments; edit config below if needed.
"""

from pathlib import Path

import torch

from classification_head import GarbageClassifier
from image_model import VISION_DIM
from text_model import TEXT_DIM
from feature_extractor import extract
from predict import predict


CACHE_INDEX = 1
MODEL_INDEX = 1
PREDICT_BOOL = True


def main() -> None:
    #set up paths for inputs and output
    cache_path = Path(f"cache/train/features_{CACHE_INDEX}.pt")
    val_path = Path(f"cache/val/features_{CACHE_INDEX}.pt")
    test_path = Path(f"cache/test/features_{CACHE_INDEX}.pt")
    save_path = Path(f"models/garbage_head_{CACHE_INDEX}_{MODEL_INDEX}.pt")

    #check to see if the cache paths exist, if the features cant be found, run feature exctractor on that path. 
    if not cache_path.exists():
        extract(cache_path)
    if not val_path.exists():
        extract(val_path)
    if not test_path.exists():
        extract(test_path)

    #hyperparameters that are used for model tuning
    epochs = 60
    batch_size = 32
    learning_rate = 3e-4
    projection_dim = 512
    hidden_dims = [1024, 512, 256]


    if not cache_path.exists():
        raise FileNotFoundError(
            f"Cache not found: {cache_path}. "
            "Run feature_extractor.py first to build the cache."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") #device setup
    #intialize high lvel wrapper
    classifier = GarbageClassifier(
        vision_dim=VISION_DIM,
        text_dim=TEXT_DIM,
        projection_dim=projection_dim,
        device=device,
        hidden_dims=hidden_dims,
    )
    #start the training loop
    classifier.fit(
        cache_path,
        val_cache=val_path if val_path.exists() else None,
        epochs=epochs,
        batch_size=batch_size,
        lr=learning_rate,
        verbose=True,
        verbose_load=True,
    )

    #save the weights and the architecture
    save_path.parent.mkdir(parents=True, exist_ok=True)
    classifier.save(save_path)
    print(f"Saved model to {save_path}", flush=True)

    if PREDICT_BOOL:
        predict(save_path, test_path)


if __name__ == "__main__":
    main()

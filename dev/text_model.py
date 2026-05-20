# This file is 1 of 4 components completed for the garbage collection project.
# It is created by 1 of the members and should be able to be easily used by other members.
# The file creates a class that extracts text embeddings from image filenames using BERT.
# The class is designed for use in a pipeline and easy integration with other components.
#
# Each image in the dataset has a descriptive filename (e.g. "Broken_Glass_5291.png").
# We clean the filename to get a short text description ("Broken Glass"), then encode it
# through BERT to get a 768-d vector. This vector is passed to the classification head
# alongside the vision vector from the image model.
#
# The pipeline is responsible for iterating over images, calling this extractor on each
# filename, and passing the resulting vectors to the classification head.

import os
import re
from typing import List, Optional, Union

import torch
from transformers import BertTokenizer, BertModel

# -----------------------------------------------------------------------------
# Constants for pipeline integration
# -----------------------------------------------------------------------------

TEXT_DIM: int = 768          # output size of bert-base-uncased [CLS] token
MODEL_NAME: str = "bert-base-uncased"
MAX_TOKEN_LEN: int = 64     # filenames are short, no need for 512


# -----------------------------------------------------------------------------
# Filename cleaning helper
# -----------------------------------------------------------------------------


def _clean_filename(filename: str) -> str:
    """
    Convert a dataset filename into a readable text description.

    The dataset filenames follow the pattern: Description_Words_<ID>.png
    We strip the path, extension, and trailing numeric ID, then replace
    underscores with spaces so BERT can tokenize it properly.

    Examples:
        'Broken_Glass_5291.png'          -> 'Broken Glass'
        'Clean_plastic_rice_bag_284.png' -> 'Clean plastic rice bag'
        'AAA_battery_5405.png'           -> 'AAA battery'
        'Apple__78.png'                  -> 'Apple'
    """
    name = os.path.splitext(os.path.basename(filename))[0]
    name = re.sub(r"_\d+$", "", name)
    name = name.replace("_", " ").strip()
    name = re.sub(r"\s+", " ", name)
    return name


# -----------------------------------------------------------------------------
# Text feature extractor: BERT encoder on cleaned filenames
# -----------------------------------------------------------------------------


class TextFeatureExtractor:
    """
    Encodes cleaned image filenames into 768-d vectors using BERT.

    Mirrors the interface of ImageFeatureExtractor so the pipeline
    can call both extractors the same way.

    Usage:
        ext = TextFeatureExtractor()

        # single file
        vec = ext.extract("Broken_Glass_5291.png")              # (1, 768)

        # batch of files (more efficient for the pipeline)
        vecs = ext.extract_batch(["Apple_63.png", "Battery_424.png"])  # (2, 768)
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        device: Optional[Union[str, torch.device]] = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def extract(self, filename: str) -> torch.Tensor:
        """
        Extract a text embedding from a single filename.

        Args:
            filename: image filename or full path
                      (e.g. 'Broken_Glass_5291.png' or '/data/Black/Broken_Glass_5291.png')
        Returns:
            Tensor of shape (1, 768).
        """
        return self.extract_batch([filename])

    def extract_batch(self, filenames: List[str]) -> torch.Tensor:
        """
        Extract text embeddings for a list of filenames in one forward pass.

        Args:
            filenames: list of image filenames or full paths.
        Returns:
            Tensor of shape (N, 768) where N = len(filenames).
        """
        texts = [_clean_filename(f) for f in filenames]

        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_TOKEN_LEN,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**tokens)

        # [CLS] token at index 0 gives a sentence-level representation
        cls_embeddings = outputs.last_hidden_state[:, 0, :]
        return cls_embeddings

    @property
    def output_dim(self) -> int:
        """Embedding dimensionality (for the classification head's text_dim)."""
        return TEXT_DIM
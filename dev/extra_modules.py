import torch
import torch.nn as nn

import torch.nn.functional as F
from typing import Tuple

#takes vision and text based vectors into a shared space mathematically, so they can be compared or combined
class FeatureProjectionModule(nn.Module):
    """
    Trainable projection of vision and text embeddings to a common dimension.
    Projects → nonlinearity → layernorm → L2 normalize
    """

    def __init__(
        self,
        vision_dim: int,
        text_dim: int,
        projection_dim: int,
    ):
        super().__init__()
        self.vision_dim = vision_dim
        self.text_dim = text_dim
        self.projection_dim = projection_dim

        self.vision_proj = nn.Sequential(
            nn.Linear(vision_dim, projection_dim),
            nn.GELU(), #smother version of relu
            nn.LayerNorm(projection_dim),
        )

        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, projection_dim),
            nn.GELU(),
            nn.LayerNorm(projection_dim),
        )

    def forward(
        self,
        vision_vec: torch.Tensor,
        text_vec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        proj_vision = self.vision_proj(vision_vec)
        proj_text   = self.text_proj(text_vec)

        proj_vision = F.normalize(proj_vision, dim=-1) #l2 normalization
        proj_text   = F.normalize(proj_text, dim=-1)

        return proj_vision, proj_text


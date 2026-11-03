"""SwiftSketch conditioned on the stroke count n.

n is read from the shape of the input (x: [bs, n, 4, 2]; batches hold one n, see
ncond/data_n.py), so the diffusion code, the classifier-free guidance wrapper and
p_sample_loop need no new argument: sampling with shape (bs, n, 4, 2) conditions on
n. The embedding of n is added to the timestep embedding, which goes into every
cross-attention memory token (model/SwiftSketch_model.py, emb_ca = emb + image), and
is kept in the unconditional branch of classifier-free guidance (mask_cond masks only
the image features).

The embedding table starts at zero, so before training the model is the public
model exactly. Its parameters (embed_timestep.embed_n.weight) are the only ones the
public checkpoint does not have; load_pretrained allows those and nothing else.
"""

import torch
import torch.nn as nn

from model.SwiftSketch_model import SwiftSketch, TimestepEmbedder
from utils.model_util import get_model_args

N_KEYS = ("embed_timestep.embed_n.weight",)


class NTimestepEmbedder(TimestepEmbedder):
    """TimestepEmbedder (same parameter names) plus a zero-initialized table of n."""

    def __init__(self, latent_dim, sequence_pos_encoder, n_values):
        super().__init__(latent_dim, sequence_pos_encoder)
        self.n_values = list(n_values)
        self.embed_n = nn.Embedding(len(self.n_values), latent_dim)
        nn.init.zeros_(self.embed_n.weight)
        self.n = None

    def forward(self, timesteps):
        if self.n not in self.n_values:
            raise ValueError(f"stroke count {self.n} not in {self.n_values}")
        emb = super().forward(timesteps)  # [1, bs, d]
        return emb + self.embed_n.weight[self.n_values.index(self.n)].view(1, 1, -1)


class SwiftSketchN(SwiftSketch):
    def __init__(self, n_values, **kwargs):
        super().__init__(**kwargs)
        self.n_values = list(n_values)
        self.embed_timestep = NTimestepEmbedder(self.latent_dim, self.sequence_pos_encoder, self.n_values)

    def forward(self, x, timesteps, image_features=None, uncond=False, scale=None):
        self.embed_timestep.n = x.shape[1]
        return super().forward(x, timesteps, image_features, uncond=uncond, scale=scale)


def create_model(args):
    """SwiftSketchN if args.n_values is not empty, otherwise the official SwiftSketch."""
    if getattr(args, "n_values", None):
        return SwiftSketchN(args.n_values, **get_model_args(args))
    return SwiftSketch(**get_model_args(args))


def load_pretrained(model, path):
    """Public (or any) checkpoint into model; only the n table may be missing."""
    state_dict = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    allowed = set(N_KEYS) if isinstance(model, SwiftSketchN) else set()
    missing = [k for k in missing if not k.startswith("clip_model.")]
    if unexpected or set(missing) - allowed:
        raise RuntimeError(f"checkpoint {path}: missing {missing}, unexpected {unexpected}")
    return missing

"""Temporal fusion model: per-bin importance from visual, audio and text features.

Each modality is projected to a common size. A bin whose modality is missing gets a learned
"missing" vector instead of fake data, and the mask itself is also an input. A Transformer
encoder then looks at the whole video, so a bin's score depends on its context."""

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class ModelConfig:
    visual_dim: int
    audio_dim: int
    text_dim: int
    hidden: int = 128
    layers: int = 2
    heads: int = 4
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


def _positions(length: int, size: int) -> torch.Tensor:
    pos = torch.arange(length).unsqueeze(1)
    div = torch.exp(torch.arange(0, size, 2) * (-math.log(10000.0) / size))
    table = torch.zeros(length, size)
    table[:, 0::2] = torch.sin(pos * div)
    table[:, 1::2] = torch.cos(pos * div)[:, : size // 2]
    return table


class TemporalFusionModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.project = nn.ModuleDict({
            "visual": nn.Linear(cfg.visual_dim, h),
            "audio": nn.Linear(cfg.audio_dim, h),
            "text": nn.Linear(cfg.text_dim, h),
        })
        self.missing = nn.ParameterDict(
            {name: nn.Parameter(torch.zeros(h)) for name in ("visual", "audio", "text")})
        self.fuse = nn.Sequential(nn.Linear(3 * h + 3, h), nn.GELU(), nn.Dropout(cfg.dropout))
        layer = nn.TransformerEncoderLayer(
            h, cfg.heads, 4 * h, cfg.dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.head = nn.Linear(h, 1)

    def forward(self, features: dict, masks: dict, padding: torch.Tensor) -> torch.Tensor:
        """features[name]: (B, T, D); masks[name]: (B, T) bool (True = present);
        padding: (B, T) bool (True = past the end of the video). Returns logits (B, T)."""
        parts = []
        for name in ("visual", "audio", "text"):
            projected = self.project[name](features[name])
            parts.append(torch.where(masks[name].unsqueeze(-1), projected,
                                     self.missing[name].expand_as(projected)))
        flags = torch.stack([masks[n].float() for n in ("visual", "audio", "text")], dim=-1)
        x = self.fuse(torch.cat([*parts, flags], dim=-1))
        x = x + _positions(x.shape[1], x.shape[2]).to(x.device)
        x = self.encoder(x, src_key_padding_mask=padding)
        return self.head(x).squeeze(-1)

"""MambaFormer and gated sequence–image fusion for a single forecast horizon."""

from pathlib import Path

import torch
from torch import nn

from lib.baselines import NEURAL_NAMES, build_baseline
from lib.images import REPRESENTATIONS
from lib.protocol import DROPOUT

IMAGE_MODELS = {"glucoimg": "spectrogram", **{f"glucoimg_{k}": k for k in REPRESENTATIONS[1:]}}
SEQUENCE_MODELS = ("seqonly", *NEURAL_NAMES)
D = 128


class MambaBlock(nn.Module):
    def __init__(self):
        super().__init__()
        from mamba_ssm import Mamba

        self.norm = nn.LayerNorm(D)
        self.mamba = Mamba(d_model=D, d_state=16, d_conv=4, expand=2)

    def forward(self, x):
        return x + self.mamba(self.norm(x))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(1, D)
        self.mamba = nn.Sequential(MambaBlock(), MambaBlock())
        layer = nn.TransformerEncoderLayer(
            D, 4, 256, dropout=DROPOUT, batch_first=True, norm_first=True
        )
        self.attention = nn.TransformerEncoder(layer, 2, nn.LayerNorm(D), enable_nested_tensor=False)

    def forward(self, x):
        return self.attention(self.mamba(self.input(x.unsqueeze(-1))))


class SeqOnly(nn.Module):
    """CGM-only regression, without image or time-of-day features."""

    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Linear(D, 1)

    def forward(self, x):
        return self.head(self.encoder(x).mean(dim=1)).squeeze(-1)


def head():
    return nn.Sequential(nn.Linear(D + 32, D), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(D, 1))


def load_dino():
    cached = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    if (cached / "hubconf.py").is_file():
        return torch.hub.load(str(cached), "dinov2_vits14", source="local", pretrained=True)
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True)


class GlucoImg(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.dino = load_dino().requires_grad_(False).eval()
        self.project = nn.Linear(384, D)
        self.tod = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 32))
        self.cross = nn.MultiheadAttention(D, 4, dropout=DROPOUT, batch_first=True)
        self.base = head()
        self.delta = head()
        self.gate = nn.Sequential(nn.Linear(2 * D + 32, D), nn.GELU(), nn.Linear(D, 1), nn.Sigmoid())
        nn.init.constant_(self.gate[-2].bias, -2.0)

    def train(self, mode=True):
        super().train(mode)
        self.dino.eval()
        return self

    def forward(self, x, rgb, time):
        seq = self.encoder(x)
        with torch.no_grad():
            patches = self.dino.forward_features(rgb)["x_norm_patchtokens"]
        if patches.shape != (len(x), 256, 384):
            raise ValueError("Expected all 16 x 16 ViT-S/14 patches")
        image = self.project(patches)
        fused, _ = self.cross(query=seq, key=image, value=image, need_weights=False)
        h_seq, h_fused, h_tod = seq.mean(1), fused.mean(1), self.tod(time)
        base = self.base(torch.cat((h_seq, h_tod), -1))
        delta = self.delta(torch.cat((h_fused, h_tod), -1))
        gate = self.gate(torch.cat((h_seq, h_fused, h_tod), -1))
        return (base + gate * delta).squeeze(-1)


def build_model(name):
    if name == "seqonly":
        return SeqOnly()
    if name in IMAGE_MODELS:
        return GlucoImg()
    return build_baseline(name)

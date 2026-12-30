"""Sequence baselines for one independently fitted glucose forecasting horizon.

Each model consumes the same 96 normalized CGM readings as SeqOnly. The
training code supplies the target for that horizon and owns all data splits.
"""

import math

import torch
from torch import nn

NEURAL_NAMES = ("lstm", "gru", "tcn", "transformer", "patchtst")
HISTORY = 96
DROPOUT = 0.1


def _check_history(x: torch.Tensor) -> None:
    if x.ndim != 2 or x.size(1) != HISTORY:
        raise ValueError(f"Expected CGM history of shape (batch, {HISTORY}), got {tuple(x.shape)}")


class _Recurrent(nn.Module):
    def __init__(self, cell):
        super().__init__()
        self.rnn = cell(1, 64, num_layers=2, batch_first=True, dropout=DROPOUT)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        _check_history(x)
        hidden, _ = self.rnn(x.unsqueeze(-1))
        return self.head(hidden[:, -1]).squeeze(-1)


class _TemporalBlock(nn.Module):
    """Residual pair of dilated convolutions with left padding only."""

    def __init__(self, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            self._conv(dilation),
            self._conv(dilation),
        )

    @staticmethod
    def _conv(dilation):
        return nn.Sequential(
            nn.ConstantPad1d((2 * dilation, 0), 0.0),
            nn.Conv1d(32, 32, kernel_size=3, dilation=dilation),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        return torch.relu(x + self.layers(x))


class _TCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=1),
            *(_TemporalBlock(2**i) for i in range(6)),
        )
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        _check_history(x)
        hidden = self.encoder(x.unsqueeze(1))
        return self.head(hidden[:, :, -1]).squeeze(-1)


class _Transformer(nn.Module):
    """Encoder-decoder Transformer queried with the final observed reading."""

    def __init__(self):
        super().__init__()
        width = 64
        self.project = nn.Linear(1, width)
        position = torch.arange(HISTORY, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(0, width, 2) / width)
        angle = position * frequencies
        self.register_buffer("positions", torch.stack((angle.sin(), angle.cos()), -1).flatten(1))
        self.drop = nn.Dropout(DROPOUT)
        self.transformer = nn.Transformer(
            d_model=width,
            nhead=4,
            num_encoder_layers=2,
            num_decoder_layers=2,
            dim_feedforward=128,
            dropout=DROPOUT,
            batch_first=True,
        )
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        _check_history(x)
        values = self.project(x.unsqueeze(-1)) * math.sqrt(self.project.out_features)
        history = self.drop(values + self.positions)
        query = self.drop(values[:, -1:] + self.positions[:1])
        output = self.transformer(history, query)
        return self.head(output[:, 0]).squeeze(-1)


class _PatchTST(nn.Module):
    """Eleven overlapping temporal patches from a single glucose channel."""

    def __init__(self):
        super().__init__()
        self.patch_len, self.stride = 16, 8
        n_patches = (HISTORY - self.patch_len) // self.stride + 1
        self.project = nn.Sequential(
            nn.Linear(self.patch_len, 128),
            nn.LayerNorm(128),
            nn.Dropout(DROPOUT),
        )
        self.positions = nn.Parameter(torch.empty(1, n_patches, 128))
        nn.init.trunc_normal_(self.positions, std=0.02)
        self.encoder = nn.Sequential(
            *(
                nn.TransformerEncoderLayer(
                    d_model=128,
                    nhead=4,
                    dim_feedforward=256,
                    dropout=DROPOUT,
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(3)
            )
        )
        self.head = nn.Sequential(nn.LayerNorm(128), nn.Flatten(1), nn.Linear(n_patches * 128, 1))

    def forward(self, x):
        _check_history(x)
        patches = x.unfold(1, self.patch_len, self.stride)
        hidden = self.encoder(self.project(patches) + self.positions)
        return self.head(hidden).squeeze(-1)


def build_baseline(name: str) -> nn.Module:
    """Construct a fresh single-output model for one horizon and seed."""
    if name == "lstm":
        return _Recurrent(nn.LSTM)
    if name == "gru":
        return _Recurrent(nn.GRU)
    if name == "tcn":
        return _TCN()
    if name == "transformer":
        return _Transformer()
    if name == "patchtst":
        return _PatchTST()
    raise ValueError(f"Unknown baseline {name!r}. Expected one of {NEURAL_NAMES}")

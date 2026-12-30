"""Time-series representations from the identical normalized 96-point history."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.signal.windows import tukey

REPRESENTATIONS = ("spectrogram", "line", "rp", "gaf", "mtf")
SIZE = 224


def norm01(a):
    span = np.ptp(a)
    return (a - a.min()) / span if span else np.zeros_like(a)


def spectrogram(x):
    # STFT with a periodic Tukey window, 16 samples, hop 4, no padding,
    # no detrending and no one-sided PSD correction.
    frames = np.lib.stride_tricks.sliding_window_view(np.asarray(x, np.float64), 16)[::4]
    stft = np.fft.rfft(frames * tukey(16, alpha=0.25, sym=False), axis=-1)
    return np.log1p(np.abs(stft) ** 2).T


def render(history, kind):
    x = np.asarray(history, dtype=np.float64)
    if x.shape != (96,) or not np.isfinite(x).all():
        raise ValueError("Expected 96 finite CGM samples")
    if kind == "line":
        # Expand the plotting axis if a held-out reading exceeds the train range.
        # Keep the sequence intact, including peaks outside [0, 1].
        lo, hi = min(0.0, x.min()), max(1.0, x.max())
        canvas = Image.new("L", (SIZE, SIZE), 255)
        ys = 211 - 199 * ((x - lo) / (hi - lo))
        points = list(zip(np.linspace(12, 211, len(x)), ys, strict=True))
        ImageDraw.Draw(canvas).line(points, fill=0, width=2)
        field = np.asarray(canvas, dtype=np.float64)
    elif kind == "spectrogram":
        field = spectrogram(x)
    elif kind == "rp":
        u = norm01(x)
        field = (np.abs(u[:, None] - u) <= 0.15).astype(float)
    elif kind == "gaf":
        u = norm01(x)
        phi = np.arccos(2 * u - 1)
        field = np.cos(phi[:, None] + phi)
    elif kind == "mtf":
        u = norm01(x)
        q = np.minimum((u * 8).astype(int), 7)
        counts = np.zeros((8, 8))
        np.add.at(counts, (q[:-1], q[1:]), 1)
        p = counts / (np.bincount(q, minlength=8)[:, None] + 1e-8)
        field = p[q[:, None], q]
    else:
        raise ValueError(f"Unknown image representation {kind}")
    image = Image.fromarray((255 * norm01(field)).astype(np.uint8)).convert("RGB")
    return image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)

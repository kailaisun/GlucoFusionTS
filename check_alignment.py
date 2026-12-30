"""Verify every distinct history and its five DINO input tensors. No image cache."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.signal.windows import tukey

from data_formatter.utils import SPLITS
from lib.engine import Inputs
from lib.images import spectrogram
from lib.models import IMAGE_MODELS
from lib.multimodal_dataset import (
    HORIZONS,
    Windows,
    load_all_splits,
    partition_digest,
    source_windows,
)
from lib.shanghai import load_windows

# Mathematical reference for the power spectrum, independent of the FFT code.
_DFT = np.exp(-2j * np.pi * np.outer(np.arange(9), np.arange(16)) / 16)
_WIN = tukey(16, 0.25, sym=False)
_INDEX = np.arange(0, 81, 4)[:, None] + np.arange(16)
_COORDS = np.linspace(12, 211, 96)
_BATCH = None


def unit(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)


def reference(history, kind):
    """Section 3.4.1. Compute expected pixels from the raw window after train scaling."""
    x = history.astype(np.float64)
    u = unit(x)
    if kind == "line":
        plane = Image.new("L", (224, 224), 255)
        lo, hi = min(0, min(x)), max(1, max(x))
        vertices = [
            (int(t), int(211 - 199 * ((v - lo) / (hi - lo)))) for t, v in zip(_COORDS, x, strict=True)
        ]
        ImageDraw.Draw(plane).line(vertices, fill=0, width=2)
        field = np.asarray(plane, float)
    elif kind == "rp":
        field = (np.abs(np.subtract.outer(u, u)) <= 0.15).astype(float)
    elif kind == "gaf":
        phi = np.arccos(2 * u - 1)
        field = np.cos(np.add.outer(phi, phi))
    elif kind == "mtf":
        state = np.clip(np.floor(u * 8).astype(int), 0, 7)
        transitions = np.bincount(state[:-1] * 8 + state[1:], minlength=64).reshape(8, 8)
        freq = np.bincount(state, minlength=8) + 1e-8
        field = (transitions / freq[:, None])[np.ix_(state, state)]
    elif kind == "spectrogram":
        expected = np.log1p(np.abs(_DFT @ (x[_INDEX] * _WIN).T) ** 2)
        # Compare before quantization. Equivalent transforms may round opposite
        # ways at uint8 boundaries. Use the verified FFT field for pixel checks.
        field = spectrogram(x)
        if not np.allclose(field, expected, atol=1e-12, rtol=1e-12):
            raise ValueError("Fourier power differs from direct DFT")
    else:
        raise ValueError(kind)
    img = Image.fromarray((255 * unit(field)).astype(np.uint8)).convert("RGB")
    return np.asarray(img.resize((224, 224), Image.Resampling.BILINEAR))


def check_row(w, datasets, i):
    x = ((w.x_raw[i] - w.scaler.low) / (w.scaler.high - w.scaler.low)).astype(np.float32)
    y = np.float32((w.y_raw[i] - w.scaler.low) / (w.scaler.high - w.scaler.low))
    (seq,), target = datasets["seqonly"][i]
    if not np.array_equal(seq.numpy(), x) or target.item() != y:
        raise ValueError("SeqOnly history or label mismatch")
    for model, kind in IMAGE_MODELS.items():
        (a, rgb, tod), label = datasets[model][i]
        if (
            not torch.equal(seq, a)
            or target.item() != label.item()
            or not np.array_equal(tod.numpy(), w.tod[i])
        ):
            raise ValueError(f"Sequence, clock or target mismatch in {kind}, row {i}")
        ref = torch.from_numpy(reference(x, kind).copy()).permute(2, 0, 1).float() / 255
        ref.sub_(torch.tensor([0.485, 0.456, 0.406])[:, None, None])
        ref.div_(torch.tensor([0.229, 0.224, 0.225])[:, None, None])
        if not torch.equal(rgb, ref):
            raise ValueError(f"Incorrect RGB tensor in {kind}, row {i}")


def initialize(w):
    global _BATCH
    torch.set_num_threads(1)
    _BATCH = (w, {key: Inputs(w, key) for key in ("seqonly", *IMAGE_MODELS)})


def chunk(bounds):
    start, stop = bounds
    for i in range(start, stop):
        check_row(*_BATCH, i)
    return stop - start


def check_views(master, workers):
    tasks = [(i, min(i + 96, len(master))) for i in range(0, len(master), 96)]
    if workers == 1:
        initialize(master)
        return sum(map(chunk, tasks))
    with mp.Pool(workers, initializer=initialize, initargs=(master,)) as pool:
        return sum(pool.imap_unordered(chunk, tasks))


def compare_rows(master, current, lookup):
    current.check_alignment()
    keys = zip(current.subject, current.segment, current.origin, strict=True)
    indices = np.array([lookup[key] for key in keys])
    for attribute in ("cohort", "subject", "segment", "origin", "x_raw", "x", "tod"):
        if not np.array_equal(getattr(master, attribute)[indices], getattr(current, attribute)):
            raise ValueError(f"Different {attribute} for the same forecast origin")
    # Time of day at the last input, not the future target.
    minutes = (current.origin - current.origin.astype("datetime64[D]")) / np.timedelta64(1, "m")
    theta = 2 * np.pi * minutes / 1440
    np.testing.assert_allclose(current.tod, np.stack([np.sin(theta), np.cos(theta)], 1), atol=1e-7)


def audit(data, out, workers, shanghai=None):
    if workers < 1:
        raise ValueError("Need at least one worker")
    torch.set_num_threads(1)
    parts, scaler = load_all_splits(data)
    report = dict(subject_partition_sha256=partition_digest(parts), groups={})
    groups = list(SPLITS) + (["external"] if shanghai else [])
    for name in groups:
        master = None
        counts = {}
        for h in HORIZONS:
            if name == "external":
                w = Windows(load_windows(shanghai, h), scaler, h)
                if not w.measured.all() or len(set(w.subject)) != 100:
                    raise ValueError("Incomplete Shanghai evaluation or unobserved target")
            else:
                w = source_windows(parts, name, scaler, h)
            if master is None:
                master = w
                keys = zip(master.subject, master.segment, master.origin, strict=True)
                lookup = {key: i for i, key in enumerate(keys)}
            compare_rows(master, w, lookup)
            counts[h] = dict(windows=len(w), measured=int(w.measured.sum()), digest=w.digest())
        print(name, "verified all horizons, checking five views per origin", len(master), flush=True)
        n = check_views(master, workers)
        if n != len(master):
            raise ValueError("Missing image pairs")
        report["groups"][name] = dict(
            horizons=counts,
            origins=n,
            checked_by_representation=dict.fromkeys(IMAGE_MODELS.values(), n),
        )
        print("PASS", name, n, "distinct origins,", n * len(IMAGE_MODELS), "RGB tensors", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("audit/alignment.json"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shanghai", type=Path)
    args = parser.parse_args()
    audit(args.data, args.out, args.workers, args.shanghai)

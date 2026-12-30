"""Trace Section 3 on real training windows without fitting or saving weights."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.signal.windows import tukey
from torch.utils.data import DataLoader

from lib.engine import Inputs
from lib.models import build_model
from lib.multimodal_dataset import HORIZONS, Windows, load_all_splits, window_rows


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def equal(actual, expected, label, tolerance=0.0):
    torch.testing.assert_close(
        actual, expected, atol=tolerance, rtol=0, msg=lambda detail: f"{label}\n{detail}"
    )


def reference_image(x):
    """Compute log(1 + |X|²) by direct Fourier summation, independent of render()."""
    samples = np.arange(16)
    starts = np.arange(0, 81, 4)
    frames = x[starts[:, None] + samples] * tukey(16, 0.25, sym=False)
    fourier = np.exp(-2j * np.pi * np.outer(np.arange(9), samples) / 16)
    power = np.log1p(np.abs(fourier @ frames.T) ** 2)
    span = np.ptp(power)
    pixels = (power - power.min()) / span if span else np.zeros_like(power)
    image = Image.fromarray((pixels * 255).astype(np.uint8)).convert("RGB")
    return np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR))


def real_batch(train, scaler, horizon):
    """Check the production Inputs against the corresponding source segment."""
    selected = {}
    for segment in train:
        if segment.cohort not in selected:
            row = next(window_rows([segment], horizon), None)
            if row is not None:
                selected[segment.cohort] = (segment, row)
    require(len(selected) == 5, "Expected one training sample from each source cohort")
    windows = Windows((row for _, row in selected.values()), scaler, horizon)
    loader = DataLoader(Inputs(windows, "glucoimg"), batch_size=len(windows), shuffle=False)
    (x, rgb, tod), labels = next(iter(loader))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    for i, (seg, row) in enumerate(selected.values()):
        origin = row["origin"]
        j = int(np.searchsorted(seg.time, origin))
        k = j + horizon // 5
        times = origin + np.arange(-95, 1) * np.timedelta64(5, "m")
        np.testing.assert_array_equal(seg.time[j - 95 : j + 1], times)
        require(seg.time[k] == origin + np.timedelta64(horizon, "m"), "Incorrect label clock")
        scale = scaler.high - scaler.low
        history = ((seg.glucose[j - 95 : j + 1] - scaler.low) / scale).astype(np.float32)
        np.testing.assert_array_equal(x[i].numpy(), history)
        require(labels[i].item() == np.float32((seg.glucose[k] - scaler.low) / scale), "Wrong label")
        minutes = (origin - origin.astype("datetime64[D]")) / np.timedelta64(1, "m")
        angle = 2 * np.pi * minutes / 1440
        np.testing.assert_allclose(tod[i].numpy(), [np.sin(angle), np.cos(angle)], atol=1e-7)
        restored = (rgb[i].permute(1, 2, 0).numpy() * std + mean) * 255
        # Direct summation and FFT can land on opposite sides of one uint8 bin.
        np.testing.assert_allclose(restored, reference_image(history), atol=1.001, rtol=0)
    require(len(torch.unique(x, dim=0)) == len(windows), "Reordering needs distinct histories")
    return (x.cuda(), rgb.cuda(), tod.cuda()), labels.cuda()


def trace(model, features):
    """forward_features bypasses DINO's __call__, so hook its patch input and final norm."""
    records = {}
    names = (
        "encoder",
        "dino.patch_embed",
        "dino.norm",
        "project",
        "tod",
        "cross",
        "base",
        "delta",
        "gate",
        "gate.2",
    )

    def hook(name):
        def record(module, args, kwargs, output):
            require(name not in records, f"Unexpected repeated invocation of {name}")
            records[name] = (args, kwargs, output)

        return record

    with ExitStack() as stack:
        for name in names:
            layer = model.get_submodule(name)
            handle = layer.register_forward_hook(hook(name), with_kwargs=True)
            stack.callback(handle.remove)
        result = model(*features)
    require(set(records) == set(names), f"Missing modules: {set(names) - set(records)}")
    return result, records


@torch.no_grad()
def check_equations(model, features, result, records):
    x, rgb, tod = features
    n = len(x)
    equal(records["encoder"][0][0], x, "CGM input")
    equal(records["dino.patch_embed"][0][0], rgb, "DINO input")
    equal(records["tod"][0][0], tod, "Time-of-day input")
    seq = records["encoder"][2]
    require(seq.shape == (n, 96, 128), "Incorrect temporal token dimensions")
    require(model.dino.patch_embed.patch_size == (14, 14), "Expected ViT-S/14")
    patches = records["dino.norm"][2][:, 1:]  # exclude the single CLS token
    require(patches.shape == (n, 256, 384), "Expected the full 16 x 16 patch grid")
    require(not patches.requires_grad, "Frozen DINO features must be detached")
    equal(records["project"][0][0], patches, "Patch order or selection")
    image = F.linear(patches, model.project.weight, model.project.bias)
    require(image.shape == (n, 256, 128), "Incorrect image projection dimensions")
    equal(records["project"][2], image, "Linear image projection")
    args, kwargs, (fused, _) = records["cross"]
    for i, (key, expected) in enumerate(
        zip(("query", "key", "value"), (seq, image, image), strict=True)
    ):
        equal(args[i] if i < len(args) else kwargs[key], expected, f"Cross-attention {key}")
    require(fused.shape == seq.shape, "Cross-attention must preserve temporal tokens")
    a, b, t = seq.mean(dim=1), fused.mean(dim=1), records["tod"][2]
    equal(records["base"][0][0], torch.cat((a, t), dim=-1), "Base head inputs")
    equal(records["delta"][0][0], torch.cat((b, t), dim=-1), "Residual head inputs")
    equal(records["gate"][0][0], torch.cat((a, b, t), dim=-1), "Gate inputs")
    gate = records["gate"][2]
    equal(gate, torch.sigmoid(records["gate.2"][2]), "Sigmoid gate")
    require(gate.shape == (n, 1) and torch.isfinite(gate).all(), "Invalid per-window gates")
    expected = (records["base"][2] + gate * records["delta"][2]).squeeze(-1)
    equal(result, expected, "Gated residual output")


def check_gradients(model, result, labels):
    require(result.shape == labels.shape == (len(labels),), "Expected one value per window")
    F.mse_loss(result, labels).backward()
    active = set()
    for name, p in model.named_parameters():
        if name.startswith("dino."):
            require(not p.requires_grad and p.grad is None, f"Gradient reached frozen {name}")
        else:
            require(p.requires_grad and p.grad is not None, f"Disconnected parameter {name}")
            require(torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}")
            if torch.count_nonzero(p.grad):
                active.add(name.split(".")[0])
    missing = {"encoder", "project", "cross", "tod", "base", "delta", "gate"} - active
    require(not missing, f"Branches without a nonzero gradient: {missing}")
    model.zero_grad(set_to_none=True)


def check(data):
    if not torch.cuda.is_available():
        raise RuntimeError("The Mamba fusion check requires a CUDA device")
    torch.manual_seed(0)
    parts, scaler = load_all_splits(data)
    train = parts["train"]
    model = build_model("glucoimg").cuda()
    model.train()
    require(not any(m.training for m in model.dino.modules()), "DINO left evaluation mode")
    model.eval()  # Disable dropout for the permutation check while retaining autograd.
    print("Section 3 fusion check on training examples only. No optimizer updates.")
    for h in HORIZONS:
        features, labels = real_batch(train, scaler, h)
        result, records = trace(model, features)
        check_equations(model, features, result, records)
        order = torch.arange(len(labels) - 1, -1, -1, device=labels.device)
        reordered = model(*(x[order] for x in features)).detach()
        equal(reordered, result.detach()[order], "Batch permutation", tolerance=1e-5)
        check_gradients(model, result, labels)
        print(
            f"PASS {h:2d} min | {len(labels)} source cohorts | CGM, image, clock, label | "
            "256 patches, Q/K/V, pooling, gate, output | permutation and gradients",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Source CSV directory")
    check(parser.parse_args().data)

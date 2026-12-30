"""Check both main models on small batches, using only train and validation data."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

from lib.engine import Inputs, build_model, predictions, restore, train_neural
from lib.interpretability import analyze
from lib.metrics import evaluate
from lib.multimodal_dataset import HORIZONS, Windows, load_all_splits, window_rows


def check(data):
    parts, scaler = load_all_splits(data)
    print("Functional checks only. No estimates of generalization.")
    print("GPU", torch.cuda.get_device_name(0))
    for h in HORIZONS:
        samples = {k: Windows(islice(window_rows(parts[k], h), 2), scaler, h) for k in ("train", "val")}
        for name in ("seqonly", "glucoimg"):
            with TemporaryDirectory() as folder:
                with redirect_stdout(StringIO()):
                    train_neural(
                        name,
                        samples["train"],
                        samples["val"],
                        folder,
                        seed=0,
                        epochs=1,
                        patience=1,
                        batch=2,
                        device="cuda",
                    )
                net = restore(build_model(name), folder).cuda()
                if name == "glucoimg" and (
                    net.dino.training or any(param.requires_grad for param in net.dino.parameters())
                ):
                    raise RuntimeError("DINOv2 weights must stay frozen")
                val = samples["val"]
                y = predictions(net, DataLoader(Inputs(val, name), batch_size=2), "cuda")
                frame, summary = evaluate(val, y)
                if len(frame) != 2 or summary["pooled"]["windows"] != 2:
                    raise RuntimeError("Invalid predictions")
                if name == "glucoimg":
                    report = analyze(net.requires_grad_(False), val, batch=2, device="cuda")
                    original = report["masking"]["original"]
                    for metric in ("mae_mgdl", "rmse_mgdl"):
                        if abs(original[metric] - summary["pooled"][metric]) > 1e-4:
                            raise RuntimeError("Unmasked replay changed")
                    print("PASS", h, "spectrogram masks and unmasked replay", flush=True)
                print("PASS", h, name, "training, best-state reload, scoring", flush=True)
                del net


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    check(parser.parse_args().data)

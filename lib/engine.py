"""Single-output, single-horizon optimization. Only train and validation enter fitting."""

import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from lib.images import render
from lib.models import IMAGE_MODELS, build_model

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4


class Inputs(Dataset):
    def __init__(self, windows, model_name):
        windows.check_alignment()
        self.windows = windows
        self.kind = IMAGE_MODELS.get(model_name)
        self.mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    def __len__(self):
        return len(self.windows)

    def pixels(self, i, seq):
        return np.array(render(seq.numpy(), self.kind))

    def __getitem__(self, i):
        # Index once, then derive the image from the actual sequence tensor.
        seq = torch.from_numpy(self.windows.x[i])
        features = (seq,)
        if self.kind:
            rgb = torch.from_numpy(self.pixels(i, seq)).permute(2, 0, 1)
            features += (
                (rgb.float() / 255 - self.mean) / self.std,
                torch.from_numpy(self.windows.tod[i]),
            )
        return features, self.windows.y[i]


def predictions(model, loader, device):
    model.eval()
    batches = []
    with torch.inference_mode():
        for features, _ in loader:
            output = model(*(x.to(device) for x in features))
            if output.shape != (len(features[0]),):
                raise ValueError("Model must predict one value per window")
            batches.append(output.cpu().numpy())
    return np.concatenate(batches)


def errors(windows, pred_norm):
    pred = windows.scaler.inverse(pred_norm)
    if pred.shape != windows.y_raw.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid prediction shape or value")
    return pred - windows.y_raw


def checkpoint_path(folder):
    return Path(folder) / "best.pt"


def restore(model, folder):
    model.load_state_dict(torch.load(checkpoint_path(folder), map_location="cpu", weights_only=True))
    return model.eval()


def train_neural(name, train, val, folder, *, seed, epochs, patience, batch, device):
    if (
        train.horizon != val.horizon
        or train.scaler != val.scaler
        or set(train.subject).intersection(val.subject)
    ):
        raise ValueError("Incompatible training and validation data")
    if min(epochs, patience, batch) < 1:
        raise ValueError("Training parameters must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    tr = DataLoader(Inputs(train, name), batch_size=batch, shuffle=True, generator=generator)
    va = DataLoader(Inputs(val, name), batch_size=batch, shuffle=False)
    model = build_model(name).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    loss_fn = nn.MSELoss()
    best, best_epoch = math.inf, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for features, label in tr:
            optimizer.zero_grad(set_to_none=True)
            pred = model(*(x.to(device) for x in features))
            if pred.shape != label.shape or pred.ndim != 1:
                raise ValueError("Targets and outputs must be matching vectors")
            loss = loss_fn(pred, label.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(label)
        mae = float(np.mean(np.abs(errors(val, predictions(model, va, device)))))
        history.append(dict(epoch=epoch, train_mse=total / len(train), val_mae_mgdl=mae))
        print(name, train.horizon, seed, history[-1], flush=True)
        if mae < best:
            best, best_epoch = mae, epoch
            torch.save(model.state_dict(), checkpoint_path(folder))
        elif epoch - best_epoch >= patience:
            break
    restore(model, folder)
    recovered = np.mean(np.abs(errors(val, predictions(model, va, device))))
    if not np.isclose(recovered, best, rtol=1e-5, atol=1e-5):
        raise ValueError("Restored checkpoint did not reproduce the best validation MAE")
    return dict(best_epoch=best_epoch, validation_mae_mgdl=best, history=history)

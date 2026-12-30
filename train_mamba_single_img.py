"""Train a single GlucoImg representation using the subject-independent pipeline.

The paper path first fits missing validation candidates at all six horizons.
Use --plan to inspect the stages without training. Model choice never uses test data.
For a prespecified MambaFormer comparison, use run.py fit --fixed-backbone.
"""

import argparse
import shlex
from pathlib import Path

from lib.models import SEQUENCE_MODELS
from lib.multimodal_dataset import HORIZONS
from run import main, parse_args, run_folder

IMAGE_NAMES = {
    "spectrogram": "glucoimg",
    **{kind: f"glucoimg_{kind}" for kind in ("line", "rp", "gaf", "mtf")},
}


def horizons(value):
    try:
        requested = [int(h) for h in value.split(",")]
    except ValueError as e:
        raise argparse.ArgumentTypeError("Expected comma-separated horizons in minutes") from e
    if not set(requested) <= set(HORIZONS) or len(requested) != len(set(requested)):
        raise argparse.ArgumentTypeError("Choose distinct horizons from 15,30,45,60,75,90")
    return requested


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("raw_data"))
    parser.add_argument("--results_dir", "--out", dest="out", type=Path, default=Path("runs/paper"))
    parser.add_argument("--image_type", choices=IMAGE_NAMES, default="spectrogram")
    parser.add_argument("--horizons", type=horizons, default=list(HORIZONS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--in_len", type=int, choices=[96], default=96)
    parser.add_argument("--fusion_mode", choices=["gated_residual"], default="gated_residual")
    parser.add_argument("--dino_pool", choices=["none"], default="none")
    parser.add_argument("--use_tod", action="store_true", default=True, help="Always enabled")
    parser.add_argument("--lr", type=float, choices=[1e-4], default=1e-4)
    parser.add_argument("--weight_decay", type=float, choices=[1e-4], default=1e-4)
    parser.add_argument("--dropout", type=float, choices=[0.1], default=0.1)
    parser.add_argument("--plan", action="store_true", help="Print equivalent run.py commands and exit")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.epochs, args.patience) < 1 or args.gpu < 0:
        parser.error("Invalid batch size, epochs, patience or device")
    return args


def stages(args):
    shared = ["--data", str(args.data), "--out", str(args.out), "--seeds", str(args.seed)]
    train = [
        *shared,
        "--device",
        f"cuda:{args.gpu}",
        "--batch",
        str(args.batch_size),
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
    ]
    image = IMAGE_NAMES[args.image_type]
    if any(run_folder(args, image, args.seed, h).exists() for h in args.horizons):
        raise FileExistsError("An image fit already exists. Choose a fresh output directory.")
    # Group candidates with the same missing horizons. Existing records are
    # independently revalidated by rank, including settings and weights.
    pending = {}
    for model in SEQUENCE_MODELS:
        missing = []
        for h in HORIZONS:
            folder = run_folder(args, model, args.seed, h)
            if not folder.exists():
                missing.append(str(h))
            elif not (folder / "fit.json").is_file():
                raise ValueError(f"Incomplete fit in {folder}")
        if missing:
            pending.setdefault(tuple(missing), []).append(model)
    for subset, models in pending.items():
        yield ["fit", *train, "--models", *models, "--horizons", *subset]
    yield ["rank", *shared]
    yield ["fit", *train, "--models", image, "--horizons", *map(str, args.horizons)]


if __name__ == "__main__":
    config = options()
    for stage in stages(config):
        print(shlex.join(["python", "run.py", *stage]), flush=True)
        if not config.plan:
            main(parse_args(stage))

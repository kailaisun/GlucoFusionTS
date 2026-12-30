"""Fit sequence candidates, rank them jointly across seeds and horizons, then train GlucoImg."""

import argparse
import shlex
from pathlib import Path

from lib.models import IMAGE_MODELS, SEQUENCE_MODELS
from lib.protocol import (
    BATCH_SIZE,
    DROPOUT,
    HISTORY,
    HORIZONS,
    LEARNING_RATE,
    MAX_EPOCHS,
    PATIENCE,
    WEIGHT_DECAY,
)
from run import check_seeds, main, parse_args, run_folder, seed_options

IMAGE_NAMES = {kind: model for model, kind in IMAGE_MODELS.items()}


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
    seed_options(parser)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    fixed = parser.add_argument_group("Fixed GlucoImg settings")
    fixed.add_argument("--in_len", type=int, choices=[HISTORY], default=HISTORY)
    fixed.add_argument("--fusion_mode", choices=["gated_residual"], default="gated_residual")
    fixed.add_argument("--dino_pool", choices=["none"], default="none")
    fixed.add_argument("--use_tod", action="store_true", default=True, help="Always enabled")
    fixed.add_argument("--lr", type=float, choices=[LEARNING_RATE], default=LEARNING_RATE)
    fixed.add_argument("--weight_decay", type=float, choices=[WEIGHT_DECAY], default=WEIGHT_DECAY)
    fixed.add_argument("--dropout", type=float, choices=[DROPOUT], default=DROPOUT)
    parser.add_argument("--plan", action="store_true", help="Print equivalent run.py commands and exit")
    args = parser.parse_args(argv)
    check_seeds(parser, args.seeds)
    if min(args.batch_size, args.epochs, args.patience) < 1 or args.gpu < 0:
        parser.error("Invalid batch size, epochs, patience or device")
    return args


def stages(args):
    common = ["--data", str(args.data), "--out", str(args.out)]
    seeds = ["--seeds", *map(str, args.seeds)]
    train = [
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
    pending = {}
    for seed in args.seeds:
        for h in args.horizons:
            folder = run_folder(args, image, seed, h)
            if folder.exists():
                raise FileExistsError(f"Image fit already exists in {folder}")
        for model in SEQUENCE_MODELS:
            missing = []
            for h in HORIZONS:
                folder = run_folder(args, model, seed, h)
                if not folder.exists():
                    missing.append(str(h))
                elif not (folder / "fit.json").is_file():
                    raise ValueError(f"Incomplete fit in {folder}")
            if missing:
                pending.setdefault((seed, tuple(missing)), []).append(model)
    for (seed, subset), models in pending.items():
        yield ["fit", *common, "--seeds", str(seed), *train, "--models", *models, "--horizons", *subset]
    yield ["rank", *common, *seeds]
    yield ["fit", *common, *seeds, *train, "--models", image, "--horizons", *map(str, args.horizons)]


if __name__ == "__main__":
    config = options()
    for stage in stages(config):
        print(shlex.join(["python", "run.py", *stage]), flush=True)
        if not config.plan:
            main(parse_args(stage))

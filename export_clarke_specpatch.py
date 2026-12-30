"""Evaluate paired forecasts on held-out subjects and export Clarke zones."""

import argparse
from pathlib import Path

from lib.protocol import BATCH_SIZE, HORIZONS
from run import check_seeds, main, parse_args, seed_options
from train_mamba_single_img import IMAGE_NAMES, horizons


def evaluation_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("raw_data"))
    parser.add_argument(
        "--out",
        "--results_dir",
        type=Path,
        default=Path("runs/paper"),
        help="Experiment directory created by the training script",
    )
    parser.add_argument("--horizons", type=horizons, default=HORIZONS)
    seed_options(parser)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--image_type", choices=IMAGE_NAMES, default="spectrogram")
    parser.add_argument(
        "--image-only", action="store_true", help="Skip an already evaluated SeqOnly model"
    )
    args = parser.parse_args(argv)
    check_seeds(parser, args.seeds)
    names = [IMAGE_NAMES[args.image_type]]
    if not args.image_only:
        names.insert(0, "seqonly")
    return [
        "test",
        "--data",
        str(args.data),
        "--out",
        str(args.out),
        "--device",
        f"cuda:{args.gpu}",
        "--batch",
        str(args.batch_size),
        "--seeds",
        *map(str, args.seeds),
        "--models",
        *names,
        "--horizons",
        *map(str, args.horizons),
    ]


if __name__ == "__main__":
    main(parse_args(evaluation_args()))

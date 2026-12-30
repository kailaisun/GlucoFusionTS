"""Evaluate frozen validation-selected models on paired held-out windows.

Each test/predictions.csv contains reference, prediction and Clarke zone per
target. Use run.py external for evaluation with ShanghaiT2DM.
"""

import argparse
from pathlib import Path

from lib.multimodal_dataset import HORIZONS
from run import main, parse_args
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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--image_type", choices=IMAGE_NAMES, default="spectrogram")
    parser.add_argument(
        "--image-only", action="store_true", help="Skip an already evaluated SeqOnly model"
    )
    args = parser.parse_args(argv)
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
        str(args.seed),
        "--models",
        *names,
        "--horizons",
        *map(str, args.horizons),
    ]


if __name__ == "__main__":
    main(parse_args(evaluation_args()))

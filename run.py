"""Train, rank and evaluate single-horizon glucose forecasting models."""

import argparse
import hashlib
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader

from lib.classical import CLASSICAL_NAMES, build_classical
from lib.engine import (
    Inputs,
    checkpoint_path,
    errors,
    predictions,
    restore,
    train_neural,
)
from lib.metrics import evaluate
from lib.models import IMAGE_MODELS, SEQUENCE_MODELS, build_model
from lib.multimodal_dataset import (
    HORIZONS,
    Windows,
    load_all_splits,
    partition_digest,
    source_hashes,
    source_windows,
)
from lib.protocol import BATCH_SIZE, DROPOUT, LEARNING_RATE, MAX_EPOCHS, PATIENCE, WEIGHT_DECAY

ALL_MODELS = (*SEQUENCE_MODELS, *IMAGE_MODELS, *CLASSICAL_NAMES)
PRIMARY = ("seqonly", "glucoimg")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def implementation():
    root = Path(__file__).resolve().parent
    modules = (
        "run.py",
        "data_formatter/base.py",
        "data_formatter/utils.py",
        "lib/baselines.py",
        "lib/classical.py",
        "lib/engine.py",
        "lib/images.py",
        "lib/interpretability.py",
        "lib/metrics.py",
        "lib/models.py",
        "lib/multimodal_dataset.py",
        "lib/protocol.py",
        "lib/shanghai.py",
    )
    return {name: sha256(root / name) for name in modules}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def run_folder(args, model, seed, h):
    return args.out / model / f"seed{seed}" / f"h{h}"


def fit(args, identity, train, val, folder):
    folder.mkdir(parents=True, exist_ok=False)
    name = identity["model"]
    if name in CLASSICAL_NAMES:
        predictor = build_classical(name, train.horizon, identity["seed"])
        predictor.fit(train.x, train.y)
        mae = np.abs(errors(val, predictor.predict(val.x))).mean()
        stats = dict(validation_mae_mgdl=float(mae))
        path = folder / "model.joblib"
        joblib.dump(predictor, path)
    else:
        stats = train_neural(
            name,
            train,
            val,
            folder,
            seed=identity["seed"],
            epochs=args.epochs,
            patience=args.patience,
            batch=args.batch,
            device=args.device,
        )
        stats.update(
            optimizer="AdamW",
            loss="MSE",
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            dropout=DROPOUT,
            epochs_limit=args.epochs,
            patience=args.patience,
            batch=args.batch,
        )
        path = checkpoint_path(folder)
    runtime = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        platform=platform.platform(),
        numpy=np.__version__,
    )
    if name not in CLASSICAL_NAMES and args.device.startswith("cuda"):
        runtime["gpu"] = torch.cuda.get_device_name(args.device)
    if name == "seqonly" or name in IMAGE_MODELS:
        runtime["mamba_ssm"] = version("mamba-ssm")
    stats.update(identity=identity, checkpoint_sha256=sha256(path), runtime=runtime)
    write_json(folder / "fit.json", stats)


def validate_record(folder, identity):
    record = json.loads((folder / "fit.json").read_text())
    if record["identity"] != identity:
        raise ValueError("Model, code, horizon, seed, source data or partition mismatch")
    if identity["model"] not in CLASSICAL_NAMES:
        if not record["history"] or not all(
            np.isfinite(row["val_mae_mgdl"]) for row in record["history"]
        ):
            raise ValueError("Missing or nonfinite validation history")
        winner = min(record["history"], key=lambda row: row["val_mae_mgdl"])
        if (
            record["best_epoch"] != winner["epoch"]
            or record["validation_mae_mgdl"] != winner["val_mae_mgdl"]
        ):
            raise ValueError("Inconsistent validation selection")
    return record


def ranking_path(args):
    return args.out / ("validation_rank_seeds_" + "_".join(map(str, args.seeds)) + ".json")


def validation_report(args, common):
    """Use only validation MAEs from the same six independent horizon fits."""
    if tuple(common) != HORIZONS:
        raise ValueError("Ranking requires all six horizons")
    ranking = {}
    fit_hashes = {}
    settings = None
    fields = ("optimizer", "loss", "lr", "weight_decay", "dropout", "epochs_limit", "patience", "batch")
    for name in SEQUENCE_MODELS:
        ranking[name] = []
        fit_hashes[name] = {}
        for h, shared in common.items():
            for seed in args.seeds:
                folder = run_folder(args, name, seed, h)
                record = validate_record(folder, dict(shared, model=name, seed=seed))
                if not all(key in record for key in fields):
                    raise ValueError("Missing sequence training settings")
                actual = {key: record[key] for key in fields}
                if settings is None:
                    settings = actual
                elif actual != settings:
                    raise ValueError("Sequence candidates used different training settings")
                if sha256(checkpoint_path(folder)) != record["checkpoint_sha256"]:
                    raise ValueError("Sequence checkpoint changed after validation")
                fit_hashes[name][f"seed{seed}/h{h}"] = sha256(folder / "fit.json")
                ranking[name].append(record["validation_mae_mgdl"])
    ordered = sorted((mean(v), name) for name, v in ranking.items())
    return dict(
        training_settings=settings,
        fit_sha256=fit_hashes,
        horizons=list(common),
        seeds=list(args.seeds),
        subject_partition_sha256=common[HORIZONS[0]]["subject_partition_sha256"],
        mean_validation_mae_mgdl={n: v for v, n in ordered},
        winner=ordered[0][1],
        validation_mae_by_model=ranking,
        aggregation="Arithmetic mean of validation MAE over all horizon and seed pairs",
    )


def selected_backbone(args, common):
    path = ranking_path(args)
    if not path.is_file():
        raise ValueError("Fit all sequence candidates and run rank with the same seeds first")
    report = validation_report(args, common)
    if json.loads(path.read_text()) != report:
        raise ValueError("Stale validation ranking. Recompute rank from the current records")
    if getattr(args, "action", None) == "fit":
        settings = report["training_settings"]
        if (args.epochs, args.patience, args.batch) != (
            settings["epochs_limit"],
            settings["patience"],
            settings["batch"],
        ):
            raise ValueError("GlucoImg and the sequence candidates must use the same training settings")
    if report["winner"] != "seqonly":
        raise ValueError(
            f"Validation selected {report['winner']}. GlucoImg requires MambaFormer (seqonly)."
        )
    return {"method": "validation", "winner": "seqonly", "report_sha256": sha256(path)}


def verify_evaluation_windows(out, action, windows):
    # A single digest enforces paired comparisons even across separate commands.
    key = out / f"{action}_h{windows.horizon}_windows.sha256"
    value = windows.digest()
    try:
        with key.open("x") as handle:
            handle.write(value + "\n")
    except FileExistsError:
        if key.read_text().strip() != value:
            raise ValueError("Different evaluation windows for the same experiment") from None


def checked_checkpoint(identity, folder):
    record = validate_record(folder, identity)
    name = identity["model"]
    classic = name in CLASSICAL_NAMES
    path = folder / "model.joblib" if classic else checkpoint_path(folder)
    if sha256(path) != record["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed since training")
    return record, path


def score(args, identity, windows, folder):
    record, path = checked_checkpoint(identity, folder)
    name = identity["model"]
    classic = name in CLASSICAL_NAMES
    mode = "test" if args.action == "interpret" else args.action
    verify_evaluation_windows(args.out, mode, windows)
    if classic:
        # Only load trusted local runs created by the fit command.
        output = joblib.load(path).predict(windows.x)
    else:
        net = restore(build_model(name), folder).requires_grad_(False).to(args.device)
        if args.action == "interpret":
            from lib.interpretability import analyze

            report = analyze(net, windows, args.batch, args.device)
            report.update(
                identity=identity,
                checkpoint_sha256=record["checkpoint_sha256"],
                window_sha256=windows.digest(),
            )
            dest = folder / args.action
            dest.mkdir(exist_ok=False)
            write_json(dest / "summary.json", report)
            return report
        data = DataLoader(Inputs(windows, name), batch_size=args.batch, shuffle=False)
        output = predictions(net, data, args.device)
    frame, summary = evaluate(windows, output)
    summary.update(
        model=name,
        horizon_min=windows.horizon,
        seed=identity["seed"],
        checkpoint_sha256=record["checkpoint_sha256"],
        backbone_selection=identity.get("backbone_selection"),
    )
    dest = folder / args.action
    dest.mkdir(exist_ok=False)
    frame.to_csv(dest / "predictions.csv", index=False)
    write_json(dest / "summary.json", summary)
    print(name, windows.horizon, identity["seed"], args.action, summary["pooled"], flush=True)


def main(args):
    source = source_hashes(args.data)
    code = implementation()
    parts, scaler = load_all_splits(args.data)
    membership = partition_digest(parts)
    lock = args.out / "subject_split.json"
    snapshot = {
        "subject_partition_sha256": membership,
        "source_sha256": source,
        "code_sha256": code,
        "fixed_backbone": getattr(args, "fixed_backbone", False),
    }
    if args.action == "fit":
        args.out.mkdir(parents=True, exist_ok=True)
        try:
            with lock.open("x") as handle:
                json.dump(snapshot, handle, indent=2)
        except FileExistsError:
            pass
    if not lock.is_file() or json.loads(lock.read_text()) != snapshot:
        raise ValueError(
            "Source or subject split mismatch, changed code or backbone protocol. Use a new experiment directory."
        )

    def inputs(h):
        train = source_windows(parts, "train", scaler, h)
        val = source_windows(parts, "val", scaler, h)
        return (
            train,
            val,
            dict(
                source=source,
                subject_partition_sha256=membership,
                code=code,
                horizon_min=h,
                minmax=asdict(scaler),
                train_digest=train.digest(),
                validation_digest=val.digest(),
                train_windows=len(train),
                validation_windows=len(val),
            ),
        )

    selection = None
    common = {}
    if args.action == "rank" or any(name in IMAGE_MODELS for name in args.models):
        if args.action != "rank" and getattr(args, "fixed_backbone", False):
            selection = {"method": "prespecified_comparison", "backbone": "seqonly"}
        else:
            common = {h: inputs(h)[2] for h in HORIZONS}
            if args.action == "rank":
                report = validation_report(args, common)
                write_json(ranking_path(args), report)
                print(
                    json.dumps({k: report[k] for k in ("winner", "mean_validation_mae_mgdl")}, indent=2)
                )
                return
            selection = selected_backbone(args, common)

    def requests(h, shared):
        for name in args.models:
            for seed in args.seeds:
                folder = run_folder(args, name, seed, h)
                identity = dict(shared, model=name, seed=seed)
                if name in IMAGE_MODELS:
                    identity["backbone_selection"] = selection
                yield identity, folder

    if args.action == "fit":
        for h in args.horizons:
            train, val, shared = inputs(h)
            for identity, folder in requests(h, shared):
                fit(args, identity, train, val, folder)
        return

    # Preflight all requested fits before scoring the first model.
    for h in args.horizons:
        if h not in common:
            common[h] = inputs(h)[2]
        for identity, folder in requests(h, common[h]):
            checked_checkpoint(identity, folder)
            if (folder / args.action).exists():
                raise FileExistsError(folder / args.action)

    reports = {seed: [] for seed in args.seeds}
    for h in args.horizons:
        if args.action in ("test", "interpret"):
            evaluation = source_windows(parts, "test", scaler, h)
        else:
            from lib.shanghai import load_windows

            evaluation = Windows(load_windows(args.shanghai, h), scaler, h)
            if len(set(evaluation.subject)) != 100 or not evaluation.measured.all():
                raise ValueError("Expected all 100 Shanghai participants and observed targets")
        for identity, folder in requests(h, common[h]):
            report = score(args, identity, evaluation, folder)
            if args.action == "interpret":
                reports[identity["seed"]].append(report)

    if args.action == "interpret":
        from lib.interpretability import aggregate

        for seed, rows in reports.items():
            combined = aggregate(rows)
            combined.update(seed=seed, horizons=list(args.horizons))
            print(json.dumps(combined, indent=2, allow_nan=False))


def seed_options(parser):
    parser.add_argument(
        "--seeds",
        "--seed",
        type=int,
        nargs="+",
        default=[0],
        help="Model seeds for one joint validation ranking",
    )


def check_seeds(parser, seeds):
    if len(set(seeds)) != len(seeds) or any(s < 0 or s >= 2**32 for s in seeds):
        parser.error("Seeds must be distinct integers from 0 through 4294967295")
    seeds.sort()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "rank", "test", "external", "interpret"])
    parser.add_argument("--data", type=Path, required=True, help="Source CSV directory")
    parser.add_argument("--out", type=Path, required=True, help="Directory for trusted local runs")
    parser.add_argument("--models", choices=ALL_MODELS, nargs="+")
    parser.add_argument(
        "--fixed-backbone",
        action="store_true",
        help="Separate prespecified MambaFormer comparison without validation ranking",
    )
    seed_options(parser)
    parser.add_argument("--horizons", type=int, choices=HORIZONS, nargs="+", default=HORIZONS)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--batch", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--shanghai", type=Path, help="External Shanghai_T2DM workbooks")
    args = parser.parse_args(argv)
    check_seeds(parser, args.seeds)
    if any(v < 1 for v in (args.epochs, args.patience, args.batch)):
        parser.error("Epochs, patience and batch size must be positive")
    if args.action == "rank":
        if args.models or args.fixed_backbone or tuple(args.horizons) != HORIZONS:
            parser.error("rank uses all sequence backbones and all six horizons")
        args.models = SEQUENCE_MODELS
    if args.action == "interpret":
        if args.models and args.models != ["glucoimg"]:
            parser.error("interpret requires the spectrogram model alone")
        args.models = ["glucoimg"]
    if not args.models:
        args.models = SEQUENCE_MODELS if args.action == "fit" and not args.fixed_backbone else PRIMARY
    if any(len(set(vals)) != len(vals) for vals in (args.models, args.horizons)):
        parser.error("Repeated model or horizon")
    if args.action == "external" and (not args.shanghai or not set(args.models) <= set(PRIMARY)):
        parser.error("external expects --shanghai and the primary models")
    if args.action != "rank" and any(m in IMAGE_MODELS or m == "seqonly" for m in args.models):
        if not args.device.startswith("cuda") or not torch.cuda.is_available():
            parser.error("The actual Mamba implementation requires a CUDA device")
    return args


if __name__ == "__main__":
    main(parse_args())

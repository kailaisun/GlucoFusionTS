"""Validation-only selection must be bound to the current fit records."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from lib.models import SEQUENCE_MODELS
from lib.multimodal_dataset import HORIZONS
from run import (
    ranking_path,
    run_folder,
    selected_backbone,
    sha256,
    validation_report,
    write_json,
)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        out = TemporaryDirectory()
        self.addCleanup(out.cleanup)
        self.args = SimpleNamespace(out=Path(out.name), seeds=[0, 1])
        self.common = {h: dict(horizon_min=h, subject_partition_sha256="test-split") for h in HORIZONS}
        for h, shared in self.common.items():
            for i, model in enumerate(SEQUENCE_MODELS):
                for seed in self.args.seeds:
                    folder = run_folder(self.args, model, seed, h)
                    folder.mkdir(parents=True)
                    (folder / "best.pt").write_bytes(b"example")
                    val = 10 + i + seed / 10
                    write_json(
                        folder / "fit.json",
                        dict(
                            identity=dict(shared, seed=seed, model=model),
                            optimizer="AdamW",
                            loss="MSE",
                            lr=1e-4,
                            weight_decay=1e-4,
                            dropout=0.1,
                            epochs_limit=30,
                            patience=5,
                            batch=32,
                            best_epoch=1,
                            history=[dict(epoch=1, val_mae_mgdl=val)],
                            validation_mae_mgdl=val,
                            checkpoint_sha256=sha256(folder / "best.pt"),
                        ),
                    )

    def test_requires_matching_validation_report(self):
        with self.assertRaisesRegex(ValueError, "rank"):
            selected_backbone(self.args, self.common)
        r = validation_report(self.args, self.common)
        self.assertEqual(len(r["validation_mae_by_model"]["lstm"]), 12)
        write_json(ranking_path(self.args), r)
        self.assertEqual(selected_backbone(self.args, self.common)["winner"], "seqonly")
        write_json(ranking_path(self.args), dict(r, winner="lstm"))
        with self.assertRaisesRegex(ValueError, "Stale"):
            selected_backbone(self.args, self.common)
        self.common[90]["subject_partition_sha256"] = "another-split"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            validation_report(self.args, self.common)

    def test_mismatched_training_settings_rejected(self):
        report = validation_report(self.args, self.common)
        write_json(ranking_path(self.args), report)
        self.args.action = "fit"
        self.args.epochs, self.args.patience, self.args.batch = 30, 5, 16
        with self.assertRaisesRegex(ValueError, "same training settings"):
            selected_backbone(self.args, self.common)
        path = run_folder(self.args, "gru", 1, 45) / "fit.json"
        record = json.loads(path.read_text())
        for key in ("batch", "patience", "epochs_limit", "lr"):
            write_json(path, dict(record, **{key: 7}))
            with self.assertRaisesRegex(ValueError, "different training settings"):
                validation_report(self.args, self.common)

    def test_ranking_is_bound_to_validation_checkpoints(self):
        write_json(ranking_path(self.args), validation_report(self.args, self.common))
        folder = run_folder(self.args, "seqonly", 0, 75)
        path = folder / "fit.json"
        (folder / "best.pt").write_bytes(b"replacement")
        record = json.loads(path.read_text())
        record["checkpoint_sha256"] = sha256(folder / "best.pt")
        write_json(path, record)
        with self.assertRaisesRegex(ValueError, "Stale validation ranking"):
            selected_backbone(self.args, self.common)

    def test_alternative_winner_not_mislabelled(self):
        path = run_folder(self.args, "seqonly", 0, 75) / "fit.json"
        record = json.loads(path.read_text())
        record["history"][0]["val_mae_mgdl"] = record["validation_mae_mgdl"] = 60
        write_json(path, record)
        r = validation_report(self.args, self.common)
        self.assertEqual(r["winner"], "lstm")
        write_json(ranking_path(self.args), r)
        with self.assertRaisesRegex(ValueError, "selected lstm"):
            selected_backbone(self.args, self.common)
        (path.parent / "best.pt").write_bytes(b"overwritten")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            validation_report(self.args, self.common)

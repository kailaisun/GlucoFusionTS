"""Training and evaluation workflow tests."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from data_formatter.base import COHORTS
from data_formatter.utils import SUBJECT_COUNTS
from lib.multimodal_dataset import HORIZONS
from run import main, validate_record, verify_evaluation_windows
from tests.test_protocol import windows


def synthetic_csv(folder):
    rng = np.random.default_rng(100)
    times = pd.date_range("2022-02-01", periods=245, freq="5min")
    for name in COHORTS:
        count = sum(SUBJECT_COUNTS[name])
        pd.DataFrame(
            {
                "id": np.repeat(1000 + np.arange(count), len(times)),
                "time": np.tile(times, count),
                "gl": rng.uniform(65, 205, count * len(times)),
            }
        ).to_csv(folder / f"{name}.csv", index=False)


class WorkflowTests(unittest.TestCase):
    def test_six_independent_fits_and_paired_outputs(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            synthetic_csv(folder)
            a = SimpleNamespace(
                action="fit",
                models=["linear", "arima"],
                horizons=HORIZONS,
                seeds=[0],
                out=folder / "runs",
                data=folder,
            )
            main(a)
            self.assertEqual(len(list(a.out.rglob("fit.json"))), 12)
            self.assertFalse(list(a.out.rglob("predictions.csv")))
            with self.assertRaises(FileExistsError):
                main(a)
            a.fixed_backbone = True
            with self.assertRaisesRegex(ValueError, "backbone protocol"):
                main(a)
            a.fixed_backbone = False
            a.action = "test"
            last = a.out / "arima" / "seed0" / "h90" / "fit.json"
            record = last.read_bytes()
            last.unlink()
            with self.assertRaises(FileNotFoundError):
                main(a)
            self.assertFalse(list(a.out.rglob("predictions.csv")))
            last.write_bytes(record)
            main(a)
            memberships = []
            for h in HORIZONS:
                path = a.out / "linear" / "seed0" / f"h{h}"
                frame = pd.read_csv(path / "test" / "predictions.csv")
                self.assertEqual(frame.subject.nunique(), 92)
                memberships.append(set(frame.subject))
                delta = pd.to_datetime(frame.target_time) - pd.to_datetime(frame.origin)
                self.assertTrue((delta == pd.Timedelta(minutes=h)).all())
                identity = json.loads((path / "fit.json").read_text())["identity"]
                with self.assertRaises(ValueError):
                    validate_record(path, dict(identity, seed=1))
            self.assertTrue(all(group == memberships[0] for group in memberships))
            (path / "model.joblib").write_bytes(b"changed")
            a.horizons = [90]
            with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
                main(a)

            (a.out / "subject_split.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "subject split mismatch"):
                main(a)

    def test_mismatched_windows_rejected(self):
        with TemporaryDirectory() as tmp:
            verify_evaluation_windows(Path(tmp), "test", windows("A"))
            with self.assertRaisesRegex(ValueError, "Different evaluation windows"):
                verify_evaluation_windows(Path(tmp), "test", windows("B"))

    def test_wrong_validation_checkpoint_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            identity = {"model": "seqonly"}
            record = dict(
                identity=identity,
                best_epoch=1,
                validation_mae_mgdl=3.0,
                history=[dict(epoch=1, val_mae_mgdl=3.0), dict(epoch=2, val_mae_mgdl=2.0)],
            )
            (path / "fit.json").write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "Inconsistent validation selection"):
                validate_record(path, identity)

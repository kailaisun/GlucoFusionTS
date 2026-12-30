"""Command-line protocol checks."""

import contextlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from data_formatter.base import DataFormatter
from export_clarke_specpatch import evaluation_args
from lib.models import SEQUENCE_MODELS
from lib.multimodal_dataset import HORIZONS
from tests.test_partition import cohort_data
from train_mamba_single_img import options, stages


class PublicCommands(unittest.TestCase):
    def test_training_plan_requires_validation_before_fusion(self):
        with TemporaryDirectory() as tmp:
            stages_ = list(stages(options(["--results_dir", tmp, "--horizons", "75,90"])))
            fit, rank, image = stages_
            self.assertEqual([s[0] for s in stages_], ["fit", "rank", "fit"])
            self.assertEqual(
                tuple(fit[fit.index("--models") + 1 : fit.index("--horizons")]), SEQUENCE_MODELS
            )
            self.assertEqual(tuple(map(int, fit[fit.index("--horizons") + 1 :])), HORIZONS)
            self.assertEqual(image[-4:], ["glucoimg", "--horizons", "75", "90"])
            self.assertNotIn("--fixed-backbone", image)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_joint_ranking_of_all_seeds(self):
        with TemporaryDirectory() as tmp:
            args = ["--results_dir", tmp, "--seeds", "4", "3", "2", "1", "0"]
            plan = list(stages(options(args)))
            self.assertEqual([cmd[0] for cmd in plan], ["fit"] * 5 + ["rank", "fit"])
            for seed, cmd in enumerate(plan[:5]):
                self.assertEqual(int(cmd[cmd.index("--seeds") + 1]), seed)
            for cmd in [*plan[-2:], evaluation_args(args)]:
                start = cmd.index("--seeds") + 1
                self.assertEqual(cmd[start : start + 5], list("01234"))

    def test_no_pooled_token_or_horizon_override(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for command in (
                ["--dino_pool", "mean"],
                ["--horizons", "15,20"],
                ["--in_len", "48"],
                ["--dropout", "0.5"],
                ["--seeds", "3", "3"],
                ["--seed", "-1"],
                ["--fusion_mode", "concat"],
            ):
                with self.assertRaises(SystemExit):
                    options(command)

    def test_held_out_clarke_predictions(self):
        args = evaluation_args(["--horizons", "75,90", "--seed", "3"])
        self.assertEqual(args[0], "test")
        self.assertEqual(args[-5:], ["seqonly", "glucoimg", "--horizons", "75", "90"])
        self.assertNotIn("--fixed-backbone", args)

    def test_dataframe_view_uses_whole_subjects(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "iglu.csv"
            cohort_data().to_csv(path, index=False)
            fmt = DataFormatter(
                dict(data_csv_path=str(path), scaling_params=dict(scaler="MinMaxScaler"))
            )
            ids = [set(f.id) for f in (fmt.train_data, fmt.val_data, fmt.test_data)]
            self.assertEqual([len(x) for x in ids], [3, 1, 1])
            self.assertEqual(len(set.union(*ids)), 5)
            fmt.reshuffle(4)
            self.assertEqual(set(fmt.test_data.id), ids[2])
            self.assertEqual(fmt.train_data.gl.max(), 1)

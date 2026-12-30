"""CPU checks for the five direct, per-horizon neural baselines."""

import unittest

import torch
from torch import nn

from lib.baselines import NEURAL_NAMES, build_baseline


class TestBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Tiny CPU batches are slower when dispatched to all cores on a large host.
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        rng = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, rng)
        torch.manual_seed(17)
        self.history = torch.rand(3, 96)

    def test_registry_and_input_contract(self):
        self.assertEqual(NEURAL_NAMES, ("lstm", "gru", "tcn", "transformer", "patchtst"))
        with self.assertRaises(ValueError):
            build_baseline("unknown")
        for name in NEURAL_NAMES:
            with self.subTest(model=name):
                model = build_baseline(name)
                for shape in ((2, 95), (2, 97), (2, 96, 1), (96,)):
                    with self.assertRaisesRegex(ValueError, "96"):
                        model(torch.zeros(shape))

    def test_independent_training_step_and_dropout(self):
        for name in NEURAL_NAMES:
            with self.subTest(model=name):
                model = build_baseline(name).train()
                other = build_baseline(name)
                self.assertTrue(
                    {p.data_ptr() for p in model.parameters()}.isdisjoint(
                        p.data_ptr() for p in other.parameters()
                    )
                )
                rates = [layer.p for layer in model.modules() if isinstance(layer, nn.Dropout)]
                rates += [
                    layer.dropout
                    for layer in model.modules()
                    if isinstance(layer, (nn.LSTM, nn.GRU, nn.MultiheadAttention))
                ]
                self.assertEqual(set(rates), {0.1})
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
                pred = model(self.history)
                self.assertEqual(pred.shape, (3,))
                nn.MSELoss()(pred, torch.tensor([0.2, 0.5, 0.7])).backward()
                for key, p in model.named_parameters():
                    self.assertIsNotNone(p.grad, key)
                    self.assertTrue(torch.isfinite(p.grad).all(), key)
                optimizer.step()
                self.assertTrue(torch.isfinite(model.eval()(self.history)).all())

    @torch.inference_mode()
    def test_batch_size_one_and_checkpoint_reload(self):
        for name in NEURAL_NAMES:
            with self.subTest(model=name):
                model = build_baseline(name).eval()
                whole = model(self.history)
                restored = build_baseline(name).eval()
                restored.load_state_dict(model.state_dict(), strict=True)
                one = restored(self.history[:1])
                self.assertEqual(one.shape, (1,))
                torch.testing.assert_close(one, whole[:1], rtol=1e-5, atol=1e-6)

    @torch.inference_mode()
    def test_tcn_left_padding_preserves_time_order(self):
        model = build_baseline("tcn").eval()
        x = self.history.unsqueeze(1)
        altered = x.clone()
        altered[:, :, 64:] += 10
        expected = model.encoder(x)
        actual = model.encoder(altered)
        self.assertEqual(actual.shape[-1], 96)
        torch.testing.assert_close(actual[:, :, :64], expected[:, :, :64])


if __name__ == "__main__":
    unittest.main()

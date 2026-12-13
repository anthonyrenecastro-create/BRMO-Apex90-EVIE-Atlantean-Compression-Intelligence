"""EVIE-CE scaffold tests. Run: python3 -m unittest training.test_evie_ce
(from repo root) or python3 training/test_evie_ce.py"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))

from corpus import generate
from evie.config import PRESETS
from evie.data import MmapCorpus, lr_at
from evie.model_numpy import TinyByteMLP
from evie.predictor import cumulative_frequencies, quantize_frequencies


class TestConfigs(unittest.TestCase):
    def test_exact_counts(self):
        expected = {
            "evie-ce-0.5m": 535392, "evie-ce-1m": 1012400,
            "evie-ce-2m": 2066112, "evie-ce-4m": 4000768,
            "evie-ce-6l256": 4787712, "evie-ce-6m": 6229760,
            "evie-ce-8m": 8224064, "evie-ce-10.72m": 10720512,
        }
        for name, count in expected.items():
            self.assertEqual(PRESETS[name].parameter_count(), count, name)

    def test_weight_accounting(self):
        cfg = PRESETS["evie-ce-10.72m"]
        self.assertEqual(cfg.weight_bytes("fp32")["stored_bytes"], 4 * 10720512)
        int4 = cfg.weight_bytes("int4")
        self.assertEqual(int4["stored_bytes"], 10720512 // 2 + 8 * cfg.tensor_count())
        self.assertEqual(int4["hutter_counted_twice_bytes"], 2 * int4["stored_bytes"])


class TestData(unittest.TestCase):
    def test_mmap_batch_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "c.bin"
            p.write_bytes(generate(seed=7, target_bytes=8192))
            with MmapCorpus([p]) as corpus:
                a = corpus.batch(seed=1, step=5, batch_size=16, context=32)
                b = corpus.batch(seed=1, step=5, batch_size=16, context=32)
                self.assertTrue(np.array_equal(a[0], b[0]))
                self.assertTrue(np.array_equal(a[1], b[1]))
                self.assertEqual(len(corpus.sha256()), 64)

    def test_lr_schedule(self):
        self.assertLess(lr_at(0, base_lr=1.0, warmup_steps=10, total_steps=100), 1.0)
        self.assertAlmostEqual(lr_at(9, base_lr=1.0, warmup_steps=10, total_steps=100), 1.0)
        self.assertAlmostEqual(lr_at(100, base_lr=1.0, warmup_steps=10, total_steps=100), 0.1)


class TestModelAndPredictor(unittest.TestCase):
    def test_training_reduces_loss_and_checkpoint_roundtrip(self):
        rng = np.random.default_rng(0)
        data = np.frombuffer(generate(seed=3, target_bytes=32768), dtype=np.uint8)
        model = TinyByteMLP(context=8, seed=0)
        losses = []
        for step in range(60):
            starts = rng.integers(0, len(data) - 9, size=256)
            ctx = np.stack([data[s:s + 8] for s in starts]).astype(np.int64)
            tgt = data[starts + 8].astype(np.int64)
            loss, grads = model.loss_and_grads(ctx, tgt)
            model.apply_grads(grads, lr=3e-3)
            losses.append(loss)
        self.assertLess(np.mean(losses[-10:]), np.mean(losses[:10]))
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "ckpt.npz"
            model.save(ckpt)
            loaded, sidecar = TinyByteMLP.load(ckpt)
            self.assertEqual(sidecar["step_count"], 60)
            ctx = np.zeros((2, 8), dtype=np.int64)
            self.assertTrue(np.allclose(model.predict_proba(ctx),
                                        loaded.predict_proba(ctx)))

    def test_frequency_quantization(self):
        rng = np.random.default_rng(1)
        probs = rng.random(257)
        probs[0] = 0.0  # zero-probability symbol must still be encodable
        freq = quantize_frequencies(probs)
        self.assertEqual(int(freq.sum()), 1 << 14)
        self.assertTrue((freq >= 1).all())
        cum = cumulative_frequencies(probs)
        self.assertEqual(len(cum), 258)
        self.assertEqual(int(cum[-1]), 1 << 14)
        self.assertTrue(np.array_equal(freq, quantize_frequencies(probs)))


if __name__ == "__main__":
    unittest.main(verbosity=2)

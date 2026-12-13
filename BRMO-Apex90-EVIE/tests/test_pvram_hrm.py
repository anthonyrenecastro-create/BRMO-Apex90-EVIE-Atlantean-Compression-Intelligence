"""Tests for HRM/pVRAM clean-room mechanisms. Run: python3 -m pytest
tests/test_pvram_hrm.py  (or unittest)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from hrm import EnsembleConfig, compress, decompress  # noqa: E402
from hrm.mixer import GRID, FixedPointLogisticMixer  # noqa: E402
from pvram import (CausalRecursiveWeighting, CognitiveTemperature,  # noqa: E402
                   ContextAdmissionPolicy, Dist, FractalHierarchy,
                   SemanticGravity, diffuse, linear_mix)

DATA = (b"<page><title>Entropy</title><text>prediction and compression "
        b"share one objective: fewer bits per byte.</text></page>\n" * 30)


class TestDist(unittest.TestCase):
    def test_normalized_and_interval_matches_frequencies(self):
        dist = linear_mix([Dist(0.001, {65: 0.7, 66: 0.2}),
                           Dist.uniform()], [0.75, 0.25])
        self.assertAlmostEqual(dist.total(), 1.0, places=9)
        freqs = dist.frequencies()
        self.assertLessEqual(sum(freqs), 1 << 15)
        for sym in (0, 65, 66, 200, 255):
            cum, freq, total = dist.interval(sym)
            self.assertEqual(freq, freqs[sym])
            self.assertEqual(cum, sum(freqs[:sym]))
            self.assertEqual(total, sum(freqs))


class TestMixer(unittest.TestCase):
    def test_fixed_point_weights_sum_to_grid(self):
        mixer = FixedPointLogisticMixer(3)
        dists = [Dist(0.001, {97: 0.9}), Dist.uniform(),
                 Dist(0.001, {98: 0.9})]
        for _ in range(200):
            mixer.mix(dists)
            mixer.update(97)
        self.assertEqual(sum(mixer.weight_ints), GRID)
        self.assertTrue(all(isinstance(w, int) for w in mixer.weight_ints))
        # The predictor that is right should gain weight.
        self.assertGreater(mixer.weights()[0], mixer.weights()[2])

    def test_deterministic(self):
        def run():
            mixer = FixedPointLogisticMixer(2)
            dists = [Dist(0.01, {1: 0.5}), Dist(0.01, {2: 0.5})]
            for sym in b"ababaabbaaab":
                mixer.mix(dists)
                mixer.update(sym)
            return mixer.weight_ints
        self.assertEqual(run(), run())


class TestRecursive(unittest.TestCase):
    def test_weights_favor_better_predictor_causally(self):
        weighter = CausalRecursiveWeighting(2)
        self.assertAlmostEqual(sum(weighter.weights()), 1.0)
        for _ in range(300):
            weighter.update([-0.1, -3.0])
        self.assertGreater(weighter.weights()[0], 0.9)


class TestTemperature(unittest.TestCase):
    def test_gamma_bounded(self):
        temp = CognitiveTemperature()
        history = bytearray(b"<title>abc")
        for _ in range(500):
            temp.update(history, -0.05)
            history.append(97)
        gamma = temp.gamma(history)
        self.assertGreaterEqual(gamma, temp.gamma_min)
        self.assertLessEqual(gamma, temp.gamma_max)


class TestResource(unittest.TestCase):
    def test_capacity_and_probation(self):
        policy = ContextAdmissionPolicy(capacity=50, probation_hits=2)
        for i in range(500):
            ctx = i.to_bytes(3, "big")
            policy.observe(ctx)
            policy.observe(ctx)
        self.assertLessEqual(len(policy.residents), 50)
        self.assertGreater(policy.prunes, 0)
        fresh = ContextAdmissionPolicy(capacity=10, probation_hits=2)
        self.assertFalse(fresh.observe(b"abc"))
        self.assertTrue(fresh.observe(b"abc"))


class TestSemanticAndFractal(unittest.TestCase):
    def test_distributions_valid(self):
        semantic = SemanticGravity()
        fractal = FractalHierarchy()
        history = bytearray()
        for sym in DATA:
            for dist in (semantic.distribution(history),
                         fractal.distribution(history)):
                self.assertAlmostEqual(dist.total(), 1.0, places=6)
            semantic.update(history, sym)
            fractal.update(history, sym)
            history.append(sym)

    def test_diffuse_moves_toward_sibling(self):
        dist = Dist(0.001, {97: 0.9})
        sibling = Dist(0.001, {98: 0.9})
        out = diffuse(dist, sibling, sparsity=1.0)
        self.assertGreater(out.p(98), dist.p(98))
        self.assertAlmostEqual(out.total(), 1.0, places=9)


class TestEnsembleArchive(unittest.TestCase):
    def test_roundtrip_each_mechanism(self):
        configs = [EnsembleConfig(),
                   EnsembleConfig(logistic=True),
                   EnsembleConfig(recursive=True),
                   EnsembleConfig(temperature=True),
                   EnsembleConfig(fractal=True),
                   EnsembleConfig(diffusion=True),
                   EnsembleConfig(semantic=True),
                   EnsembleConfig(resource=True),
                   EnsembleConfig(logistic=True, recursive=True,
                                  temperature=True, fractal=True,
                                  diffusion=True, semantic=True,
                                  resource=True)]
        for cfg in configs:
            archive = compress(DATA, cfg)
            self.assertEqual(decompress(archive), DATA)

    def test_empty_and_random(self):
        self.assertEqual(decompress(compress(b"")), b"")
        data = bytes(range(256)) * 4
        cfg = EnsembleConfig(logistic=True, semantic=True, resource=True)
        self.assertEqual(decompress(compress(data, cfg)), data)

    def test_malformed_rejected(self):
        archive = bytearray(compress(DATA, EnsembleConfig()))
        archive[0] ^= 0xFF
        with self.assertRaises(Exception):
            decompress(bytes(archive))


if __name__ == "__main__":
    unittest.main()

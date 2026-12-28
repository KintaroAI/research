"""Shared column smoke tests. Numbers match the original Makefile checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from column import SoftWTACell
from main import make_temporal_clustered_data
from metrics import (compute_sqm, confidence_gap, lock_in_score, normalized_mutual_info,
                     prototype_spread, purity, usage_gini, winner_consistency, winner_entropy)
from output_name import next_output


def train_clusters(seed=0, n=16, steps=2000):
    rng = np.random.default_rng(seed)
    centers = torch.tensor(rng.standard_normal((4, n)), dtype=torch.float32)
    centers /= centers.norm(dim=1, keepdim=True)
    cell = SoftWTACell(n, 4, temperature=0.3, lr=0.05)
    winners = [[] for _ in centers]
    for _ in range(steps):
        i = rng.integers(4)
        winner, _ = cell.update(centers[i] + torch.randn(n) * 0.1)
        winners[i].append(winner)
    return cell, centers, winners


def train_traces(mode, seed, steps):
    traces, labels, _ = make_temporal_clustered_data(4, 16, steps, T=10, seed=seed)
    cell = SoftWTACell(16, 4, temperature=0.5, lr=0.05, match_threshold=0.1, temporal_mode=mode)
    winners = [[] for _ in range(4)]
    for trace, i in zip(traces, labels, strict=True):
        winner, _ = cell.update(torch.from_numpy(trace))
        winners[i].append(winner)
    return cell, winners


class CellTests(unittest.TestCase):
    def setUp(self):
        # Keep prototypes and noisy inputs reproducible even for a single focused test.
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.default_generator.manual_seed(0)

    def check_separation(self, winners, window):
        self.assertGreaterEqual(min(map(len, winners)), window)
        modes = [int(np.bincount(values[-window:]).argmax()) for values in winners]
        self.assertGreaterEqual(len(set(modes)), 3, f'cluster modes {modes}')

    def test_01_probabilities(self):
        probs = SoftWTACell(16, 8).forward(torch.randn(16))
        self.assertEqual(probs.shape, (8,))
        self.assertLess(abs(probs.sum().item() - 1.0), 1e-5)
        self.assertTrue((probs >= 0).all())

    def test_02_batch_shape(self):
        probs = SoftWTACell(16, 8).forward(torch.randn(4, 16))
        self.assertEqual(probs.shape, (4, 8))

    def test_03_winner_and_match(self):
        winner, quality = SoftWTACell(16, 8).update(torch.randn(16))
        self.assertIn(winner, range(8))
        self.assertTrue(-1.0 <= quality <= 1.0, quality)

    def test_04_noise_spreads_winners(self):
        cell = SoftWTACell(16, 8, temperature=0.5, lr=0.05)
        winners = {cell.update(torch.randn(16))[0] for _ in range(500)}
        self.assertGreaterEqual(len(winners), 4)

    def test_05_cluster_separation(self):
        _, _, winners = train_clusters()
        self.check_separation(winners, 200)

    def test_06_state_roundtrip(self):
        trained, _, _ = train_clusters()
        restored = SoftWTACell.from_state_dict(trained.state_dict())
        self.assertTrue(torch.allclose(trained.prototypes, restored.prototypes))
        self.assertTrue(torch.allclose(trained.usage, restored.usage))

    def test_14_correlation_probabilities(self):
        cell = SoftWTACell(16, 4, temporal_mode='correlation')
        probs = cell.forward(torch.randn(16, 10))
        self.assertEqual(probs.shape, (4,))
        self.assertLess(abs(probs.sum().item() - 1.0), 1e-5)
        self.assertTrue((probs >= 0).all())

    def test_15_correlation_winner_and_match(self):
        cell = SoftWTACell(16, 4, temporal_mode='correlation')
        winner, quality = cell.update(torch.randn(16, 10))
        self.assertIn(winner, range(4))
        self.assertTrue(0.0 <= quality <= 1.0, quality)

    def test_16_correlation_separation(self):
        _, winners = train_traces('correlation', seed=42, steps=3000)
        self.check_separation(winners, 200)

    def test_17_zero_trace_is_uniform(self):
        cell = SoftWTACell(16, 4, temporal_mode='correlation')
        probs = cell.forward(torch.zeros(16, 10))
        self.assertLess((probs.max() - probs.min()).item(), 1e-3)

    def test_18_correlation_roundtrip(self):
        trained, _ = train_traces('correlation', seed=42, steps=3000)
        restored = SoftWTACell.from_state_dict(trained.state_dict())
        self.assertEqual(restored.temporal_mode, 'correlation')
        self.assertTrue(torch.allclose(trained.prototypes, restored.prototypes))

    def test_19_zero_input_is_uniform_and_preserves_prototypes(self):
        cell, _, _ = train_clusters(seed=7, steps=3000)
        before = cell.prototypes.clone()
        zero = torch.zeros(16)
        probs = cell.forward(zero)
        self.assertLess((probs.max() - probs.min()).item(), 1e-3)
        for _ in range(5000):
            cell.update(zero)
        self.assertLess((cell.prototypes - before).norm(dim=1).max().item(), 0.01)

    def test_20_extending_inputs_preserves_winner(self):
        cell, centers, _ = train_clusters(seed=20, n=8)
        x = centers[0] + torch.randn(8) * 0.1
        winner = cell.forward(x).argmax().item()
        before = cell.prototypes.clone()
        cell.extend_inputs(2)
        self.assertEqual(cell.n_inputs, 10)
        self.assertEqual(cell.prototypes.shape, (4, 10))
        self.assertTrue(torch.equal(cell.prototypes[:, :8], before))
        self.assertEqual(cell.prototypes[:, 8:].count_nonzero().item(), 0)
        self.assertEqual(cell.forward(torch.cat((x, torch.zeros(2)))).argmax().item(), winner)

    def test_21_removing_inputs_renormalizes(self):
        cell = SoftWTACell(8, 4, temperature=0.3, lr=0.05)
        cell.remove_inputs([6, 7])
        self.assertEqual(cell.n_inputs, 6)
        self.assertEqual(cell.prototypes.shape, (4, 6))
        self.assertLess((cell.prototypes.norm(dim=1) - 1.0).abs().max().item(), 1e-5)

    def test_22_streaming_probabilities(self):
        cell = SoftWTACell(16, 4, temporal_mode='streaming')
        probs = cell.forward(torch.randn(16))
        self.assertEqual(probs.shape, (4,))
        self.assertLess(abs(probs.sum().item() - 1.0), 1e-5)
        self.assertTrue((probs >= 0).all())

    def test_23_streaming_winner_and_match(self):
        cell = SoftWTACell(16, 4, temporal_mode='streaming')
        x = torch.randn(16)
        cell.forward(x)
        winner, quality = cell.update(x)
        self.assertIn(winner, range(4))
        self.assertTrue(0.0 <= quality <= 1.0, quality)

    def test_24_streaming_separation(self):
        """Separate sustained sources. C104 found one mode with random sources and decay 0.9."""
        # Redrawing the source every frame mixes its variance with other sources.
        # Use the T=10, decay=0.5 profile documented in column/README.md and C12.
        traces, labels, _ = make_temporal_clustered_data(4, 16, 500, T=10, seed=42)
        cell = SoftWTACell(16, 4, temperature=0.5, lr=0.05, match_threshold=0.1,
                           temporal_mode='streaming', streaming_decay=0.5)
        winners = [[] for _ in range(4)]
        for trace, i in zip(traces, labels, strict=True):
            for sample in trace.T:
                winner, _ = cell.update(torch.from_numpy(sample))
                winners[i].append(winner)
        self.assertEqual(sum(map(len, winners)), 5000)
        self.check_separation(winners, 300)

    def test_24b_streaming_decay(self):
        # An impulse followed by silence exercises the original long memory setting.
        cell = SoftWTACell(16, 4, match_threshold=0.1, temporal_mode='streaming',
                           streaming_decay=0.9)
        x = torch.randn(16)
        projection = cell.prototypes @ x
        cell.forward(x)
        mean = 0.1 * projection
        variance = 0.1 * (projection - mean).square()
        self.assertTrue(torch.allclose(cell.proj_mean, mean))
        self.assertTrue(torch.allclose(cell.proj_var, variance))
        probs = cell.forward(torch.zeros_like(x))
        mean = 0.9 * mean
        variance = 0.9 * variance + 0.1 * mean.square()
        self.assertTrue(torch.allclose(cell.proj_mean, mean))
        self.assertTrue(torch.allclose(cell.proj_var, variance))
        self.assertTrue(torch.allclose(probs, torch.softmax(variance / cell.temperature, dim=0)))

    def test_25_streaming_trace(self):
        cell = SoftWTACell(16, 4, temporal_mode='streaming')
        x = torch.randn(16, 10)
        probs = cell.forward(x)
        self.assertEqual(probs.shape, (4,))
        self.assertLess(abs(probs.sum().item() - 1.0), 1e-5)
        winner, _ = cell.update(x, probs)
        self.assertIn(winner, range(4))

    def test_26_streaming_trace_separation(self):
        _, winners = train_traces('streaming', seed=99, steps=5000)
        self.check_separation(winners, 300)

    def test_27_streaming_roundtrip(self):
        trained, _ = train_traces('streaming', seed=99, steps=5000)
        restored = SoftWTACell.from_state_dict(trained.state_dict())
        self.assertEqual(restored.temporal_mode, 'streaming')
        self.assertTrue(torch.allclose(trained.prototypes, restored.prototypes))
        self.assertTrue(torch.allclose(trained.proj_mean, restored.proj_mean))
        self.assertTrue(torch.allclose(trained.proj_var, restored.proj_var))


class OutputTests(unittest.TestCase):
    def test_07_output_name(self):
        with TemporaryDirectory() as base:
            exp = Path(base) / 'exp_00001'
            first = Path(next_output(1, 'test', base_dir=base))
            self.assertEqual(first, exp / '001_test')
            # next_output suggests a path. The caller creates the run directory.
            first.mkdir()
            second = Path(next_output(1, 'test2', base_dir=base))
            self.assertEqual(second, exp / '002_test2')


class MetricTests(unittest.TestCase):
    def setUp(self):
        self.perfect = np.repeat(np.arange(4), 3)
        self.sharp = np.array([[0.9, 0.05, 0.03, 0.02], [0.85, 0.1, 0.03, 0.02]])

    def test_08_perfect_separation(self):
        w = self.perfect
        self.assertLess(abs(purity(w, w, 4) - 1.0), 1e-6)
        self.assertLess(abs(normalized_mutual_info(w, w) - 1.0), 1e-6)
        self.assertLess(abs(winner_entropy(w, 4) - 1.0), 1e-6)
        self.assertLess(abs(usage_gini(w, 4)), 1e-6)

    def test_09_collapsed(self):
        winners = np.zeros(100, dtype=int)
        self.assertLess(abs(winner_entropy(winners, 4)), 1e-6)
        self.assertGreater(usage_gini(winners, 4), 0.5)

    def test_10_mixed_assignments_have_low_nmi(self):
        mixed = np.tile(np.arange(4), 3)
        self.assertLess(normalized_mutual_info(mixed, self.perfect), 0.5)

    def test_11_confidence_gap(self):
        flat = np.array([[0.3, 0.25, 0.25, 0.2], [0.28, 0.27, 0.25, 0.2]])
        self.assertGreater(confidence_gap(self.sharp), confidence_gap(flat))

    def test_12_prototype_spread(self):
        self.assertLess(abs(prototype_spread(np.eye(4, dtype=np.float32)) - 1.0), 1e-6)
        self.assertLess(abs(prototype_spread(np.ones((4, 4), dtype=np.float32))), 1e-6)

    def test_13_sqm_pipeline(self):
        probs = self.sharp[:1].repeat(12, axis=0)
        scores = compute_sqm(self.perfect, probs, np.eye(4, dtype=np.float32), 4, labels=self.perfect)
        self.assertIn('winner_entropy', scores)
        self.assertIn('nmi', scores)
        self.assertIn('confidence_gap', scores)
        self.assertIn('prototype_spread', scores)
        self.assertIn('consistency', scores)

    def test_13b_consistency(self):
        self.assertLess(abs(winner_consistency(self.perfect, self.perfect) - 1.0), 1e-6)
        scattered = np.array([0, 1, 2, 3, 1, 2, 3, 0, 2, 3, 0, 1])
        self.assertLess(winner_consistency(scattered, self.perfect), 0.5)

    def test_13c_lock_in(self):
        snapshots = [dict(nmi=x, frame=1000*i) for i, x in enumerate([0.2, 0.7, 0.85, 0.9, 0.91], 1)]
        value, frame = lock_in_score(snapshots, 'nmi')
        self.assertLess(abs(value - 0.905), 0.01)
        self.assertEqual(frame, 3000)


if __name__ == '__main__':
    unittest.main()

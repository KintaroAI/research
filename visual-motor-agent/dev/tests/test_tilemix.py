"""Control histograms, detector-independent assignment, trace and source checks."""
import numpy as np
import pytest
import torch

from tilemix import normalized, permute, verify_prior


def test_random_positions_retain_exact_counts_each_step():
    q = np.array([[0, 64, 0], [10, 11, 43], [32, 32, 0], [32, 32, 0], [0, 0, 64]])
    z = permute(q, [412, 0])
    assert z.dtype == np.int8 and z.shape == (len(q), 8, 8)
    np.testing.assert_array_equal(z, permute(q, [412, 0]))
    assert not np.array_equal(z[2], z[3])
    assert not np.array_equal(z, permute(q, [412, 1]))
    for i, count in enumerate(q):
        assert [int((z[i] == val).sum()) for val in (1, -1, 0)] == list(count)


def test_corrupted_histograms_fail():
    for q in ([[20, 20, 23]], [[1, 64, -1]], [[1.5, 60, 2.5]]):
        with pytest.raises((ValueError, AssertionError, RuntimeError)):
            permute(np.array(q), 412)


def test_equal_mass_per_model_with_different_maps():
    source = torch.tensor(permute(np.array([[5, 50, 9]]), 4)[0]).float()
    masks = normalized(source, .5)
    for j, sign in enumerate((1, -1)):
        expected = np.choose(source.numpy().astype(int)*sign+1, [.5, 1., 1.5])
        np.testing.assert_allclose(masks[j].numpy(), expected/expected.mean(), rtol=1.e-6)
    assert torch.equal(normalized(torch.zeros_like(source), .5), torch.ones_like(masks))


def test_source_authentication(tmp_path):
    (tmp_path/"SHA256RESULT").write_text("unverified\n")
    (tmp_path/"summary.json").write_text("{}")
    with pytest.raises((ValueError, AssertionError, RuntimeError)):
        verify_prior(tmp_path, "summary.json")

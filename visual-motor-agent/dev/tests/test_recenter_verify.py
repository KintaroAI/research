"""Task 00428. Check calibration membership and exact synthetic hook parity on CPU."""
import numpy as np
import pytest
import torch

from latent_wm import Model
import movecheck
from printed_train import MODEL
import recenter
import recenter_verify as check
import square_world


def test_pool_excludes_both_splits_and_only_distinct_cells():
    assert check.ARMS == recenter.FULL and check.TICKS == recenter.TICKS
    assert check.PROBE == recenter.PROBE and check.audit.PARENT == recenter.SOURCE
    excluded, _ = movecheck.layouts()
    all_pairs = {(i, j) for i in range(36) for j in range(36) if i != j}
    expected = sorted(all_pairs-set(map(tuple, excluded)))
    actual = check.calibration(excluded[::-1])
    assert actual.shape == (852, 2) and actual.dtype == np.int16
    assert list(map(tuple, actual)) == expected
    check.audit.exact(actual, recenter.complement(excluded), "calibration")
    for wrong in (excluded[0], (2, 2), (-1, 3), (0, 36)):
        bad = excluded.copy()
        bad[-1] = wrong
        with pytest.raises(ValueError):
            check.calibration(bad)
    with pytest.raises(ValueError):
        check.calibration(excluded[:180])


def test_histories_have_unmarked_repeated_clips_and_short_final_batch():
    class Codec:
        @staticmethod
        def eye(clips):
            assert clips.shape[1:] == (4, 64, 64)
            assert torch.equal(clips[:, :1].expand_as(clips), clips)
            return clips[:, :1, :4, :4].expand(-1, 64, -1, -1)

    images = np.broadcast_to(np.arange(67, dtype=np.uint8)[:, None, None], (67, 64, 64)).copy()
    batches = check.codes(Codec(), images, "cpu")
    assert [len(batch) for batch in batches] == [64, 3]
    z = torch.cat(batches)
    expected = torch.arange(67).float()/255
    assert torch.equal(z, expected[:, None, None, None, None].expand_as(z))


@torch.inference_mode()
def test_direct_l6_matches_frozen_hook_and_rejects_alterations(tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(428).get_state())
        model = Model(MODEL).eval().requires_grad_(False)
    pairs = check.calibration(movecheck.layouts()[0])[[0, 179, -1]]
    images = check.square_check.render()[tuple(pairs.T)]
    reference = square_world.boards()[tuple(pairs.T)]
    histories = torch.from_numpy(reference).unsqueeze(1).repeat(1, 24, 1, 1)
    hooked = movecheck.capture(model, model.predictor, histories)["L6"]
    vector = torch.nn.utils.parameters_to_vector(model.predictor.parameters())
    z = check.codes(model, images, "cpu")
    direct = check.features(vector, z)
    path = tmp_path/"fixture.npz"
    np.savez(path, L6=hooked)
    check.audit.compare(path, dict(L6=direct))
    direct[0, 0] += 0.25
    with pytest.raises(ValueError, match="L6"):
        check.audit.compare(path, dict(L6=direct))
    np.savez(path, L6=direct, labels=[0, 1, 2])
    with pytest.raises(ValueError, match="fields"):
        check.audit.compare(path, dict(L6=direct))

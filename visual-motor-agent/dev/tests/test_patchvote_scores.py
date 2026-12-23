"""Task 00408. Exact replay, model identities and paired target accounting."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import patchvote
import patchvote_check as audit
import patchvote_scores as read


def table():
    local = np.full((2, 10, 8, 8), .375, np.float32)
    # First global winner T6 beats T2. In the top left tile the candidates tie.
    local[0, 5] = .125
    local[0, 1] = .25
    local[0, 5, :2, :2] = .25
    local[0, 1, 4:6, 6:] = .0625
    local[0, 9, 5, 6] = .03125
    return local.mean((2, 3)), local


def test_local_tie_and_global_tie_use_different_ids():
    loss, local = table()
    pick = audit.maps(loss, local)
    assert pick["ids"].tolist() == [[5, 1], [0, 1]]
    assert pick["hard"][0, 0, 0] == 5 and pick["all"][0, 0, 0] == 1
    assert pick["coarse"][0, 0, 0] == 5 and pick["coarse"][0, 2, 3] == 1
    assert pick["hard"][0, 5, 6] == 1 and pick["all"][0, 5, 6] == 9
    assert pick["soft"][0, 5, 6] > .5 and pick["global_weight"][0] < .5
    assert np.all(pick["hard"][1] == 0)
    assert np.all(pick["soft"][1] == .5)
    assert np.isclose(audit.weight(np.float32(0), np.float32(.000002)), .25)
    with pytest.raises(AssertionError):
        audit.maps(loss*.5, local)


def test_indexing_and_unnormalized_grid_placement():
    pick = audit.maps(*table())
    codes = np.arange(2*2*2*64*4*4).reshape(2, 2, 2, 64, 4, 4)
    ballot = audit.runner(pick["ids"], pick["coarse"])
    out = audit.merge(codes, ballot)
    expected = codes[:, 0].copy()
    expected[0, :, :, 2, 3] = codes[0, 1, :, :, 2, 3]
    np.testing.assert_array_equal(out, expected)
    with pytest.raises(ValueError):
        audit.runner(pick["ids"], pick["all"])


def test_independent_methods_check_actual_composition_and_reject_tampering():
    class Decoder:
        def paint(self, z):
            return torch.zeros(len(z), 8, 64, 64)

    loss, local = map(torch.from_numpy, table())
    images = torch.rand((2, 10, 8, 64, 64), generator=torch.Generator().manual_seed(13))
    grids = torch.zeros((2, 10, 2, 64, 4, 4))
    choices = patchvote.selection(loss, local)
    out, pair, _ = patchvote.compose(Decoder(), images, grids, choices)
    arrays = dict(loss=loss.numpy(), local=local.numpy(), pair=pair[:, :, 7].numpy())
    arrays.update({key: x.numpy() for key, x in choices.items()})
    arrays.update({key: patchvote.pixels(x[:, 7]).numpy() for key, x in out.items()})
    candidates = patchvote.pixels(images[:, :, 7]).numpy()
    audit.check_maps(arrays, candidates)
    for field in ("ids", "hard", "all", "coarse", "Whole", "Mean", "Global",
                  "Hard", "Soft", "Coarse", "All"):
        bad = {**arrays, field: arrays[field].copy()}
        bad[field].flat[0] ^= 1
        with pytest.raises(AssertionError):
            audit.check_maps(bad, candidates)


def test_usage_global_pair_vs_other_contributors():
    shares = read.usage(audit.maps(*table()))
    assert shares["Whole"]["second"] == shares["Whole"]["both"] == 0
    assert shares["Mean"]["both"] == 2
    assert shares["Hard"]["both_pct"] == 50
    assert shares["Hard"]["second"] == 100*4/128
    assert shares["All"]["other"] == 100/128
    assert shares["Coarse"] == shares["Latent"]
    assert shares["Soft"]["mixed"] == 2
    twice = read.combine_usage([shares["Hard"]]*2)
    assert twice["n"] == 4 and twice["mixed"] == 2
    assert twice["first_ids"] == [2, 0, 0, 0, 0, 2, 0, 0, 0, 0]


def test_pair_by_object_ignores_ineligible_and_keeps_wrong_locations():
    ok = np.array([[1, 1, 1, 1, 1, 0]], bool)
    x = np.array([[1, 1, 0, 0, 0, 0]], bool)
    y = np.array([[0, 1, 1, 0, 0, 0]], bool)
    miss = np.array([[0, 0, 0, 1, 0, 0]], bool)
    new, old = {"food": (ok, x, miss)}, {"food": (ok, y, miss)}
    assert read.paired(new, old)["food"] == dict(gain=1, loss=1, both=1, neither=2)
    assert read.group_counts(new)["food"] == [dict(n=5, hits=2, misses=1)]
    with pytest.raises(ValueError):
        read.paired({"food": (ok, x, x)}, old)


def test_average_gate_and_recording_mixed_signs():
    def row(a, food):
        score = dict.fromkeys(read.METRICS, 20.)
        score.update(A=a, food=food)
        groups = {k: [v]*4 for k, v in score.items()}
        if a == 23:
            groups["A"] = [19, 24, 24, 25]
        return dict(pct=score, groups=groups)

    base = [row(20, 20)]*6
    result = read.contrast([row(23, 18)]*4+[row(20, 18)]*2, base)
    assert result["promising"] == ["A"] and result["general"]
    assert result["wins"]["A"] == 4 and result["mean"]["A"] == 2
    assert result["uneven"]["A"] and not result["uneven"]["ball"]
    loss = read.contrast([row(24, 17.9)]*6, base)
    assert loss["promising"] == ["A"] and not loss["general"]
    assert read.contrast([row(26, 20)]*3+base[:3], base)["promising"] == []

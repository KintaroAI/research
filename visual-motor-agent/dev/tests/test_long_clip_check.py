"""Independent recount checks for vm-00159. No training or archived files required."""
import json

import numpy as np
import pytest

import long_clip_check as C


def test_threshold_counts_and_shared_exams():
    # A lead of 92 discs over six checkpoints rounds to 3.0 points but falls short.
    base = np.full((4, 2, 6), 100)
    wins = base.copy()
    wins[..., 0] += 93
    wins[0, 0, 0] -= 1
    assert C.verdict(wins, base) == "ahead"
    assert C.verdict(base, wins) == "behind"
    wins[1, 1, 0] -= 1
    assert C.verdict(wins, base) == C.verdict(base, wins) == "unresolved"


def test_omissions_keep_checkpoint_pairing_only_across_models():
    first = np.full((4, 2, 6), 100)
    last = first.copy()
    last[..., 2] += 93
    paired = list(C.omissions(last, first, paired=True))
    separate = list(C.omissions(last, first, paired=False))
    assert paired == ["ahead"] * 2 + ["unresolved"] + ["ahead"] * 3
    assert separate[::2] == paired and separate[1::2] == ["ahead"] * 6


def test_missed_objects_have_no_measured_area():
    values = np.array([[[1., 5.], [1.5, 6.]], [[2., 4.], [0., 6.]]])
    valid = np.zeros_like(values, dtype=bool)
    valid[0, :, 0] = True
    np.testing.assert_equal(C.areas(values, valid), [1.25, np.nan])


def test_input_stream_and_bad_checkpoints(tmp_path):
    rows = [{"step": 1000, "pred_copy": 1, "pred_mean": 2}, {"step": 2000, "pred_copy": 3, "pred_mean": 4}]
    log = tmp_path / "metrics.jsonl"
    log.write_text("\n".join(map(json.dumps, rows)))
    assert C.inputs(tmp_path, 2000) == [(1, 2), (3, 4)]
    with pytest.raises(AssertionError):
        C.inputs(tmp_path, 3000)
    rows[0]["pred_mean"] = float("nan")
    log.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError):
        C.inputs(tmp_path, 2000)


def test_working_offsets_and_missing_direction_controls():
    rng = np.random.default_rng(59)
    record = dict(rec_sq=np.full((256, 8), 4096.), rec_dist=np.zeros((4, 256, 8)),
                  rec_found=np.ones((4, 256, 8), dtype=bool), rec_area=np.ones((4, 256, 8)),
                  kinds=np.array(["food", "food", "poison", "poison"]), sq=np.ones((256, 16)),
                  still_held=np.zeros(2), still_sq=np.ones((256, 16)), loop_sq=np.ones((256, 16)),
                  pair_kind=np.repeat([0, 1], 512), right=np.zeros(1024, bool), tie=np.ones(1024, bool))
    record["loop_sq"][:, :7] = rng.uniform(1, 2, (256, 7))
    out = C.controls(record, 8, np.ones(256))
    np.testing.assert_equal(out["direction"], [.5, .5])
    np.testing.assert_equal(out["rec_rmse"], [1.] * 8)
    record["loop_sq"][17, 7] = 2
    with pytest.raises(AssertionError):
        C.controls(record, 8, np.ones(256))

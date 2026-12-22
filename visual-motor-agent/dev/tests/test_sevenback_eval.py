"""Task 00379. Match vm-00363 Key counts using only selected forecasts."""
from concurrent.futures import Future

import numpy as np
import pytest

import sevenback_eval as V


def test_lossless_wrapping_delta_always_uses_the_opening():
    first = np.array([0, 255, 9, 254], np.uint8)
    second = np.array([255, 0, 8, 233], np.uint8)
    sample = np.array([1], np.uint8)
    anchor = "abc", first
    initial = V.pack("abc", first, sample, anchor)
    assert set(initial) == {"sample", "pixels"}
    record = V.pack("def", second, sample, anchor)
    assert set(record) == {"sample", "base", "delta"} and record["base"].item() == "abc"
    np.testing.assert_array_equal(record["delta"]+first, second, strict=True)
    np.testing.assert_array_equal(record["sample"], sample, strict=True)


def test_mixed_reader_requires_only_the_selected_hashes_and_keeps_original_order():
    values = np.arange(16).reshape(8, 2)
    cache = {("D", key):Future() for key in ("old", "new")}
    cache["D", "old"].set_result(values)
    cache["D", "new"].set_result(-values)
    names = ("unused", "old", "old", "unused", "unused", "new")
    ids = np.array([5, 1, 2, 5, 5, 5, 1, 2], np.uint8)
    answers = V.gather(cache, "D", names, ids)
    np.testing.assert_array_equal(answers, np.where(ids[:, None] == 5, -values, values))
    np.testing.assert_array_equal(cache["D", "old"].result(), np.arange(16).reshape(8, 2))


def test_scores_match_all_prior_visual_reader_fields():
    rng = np.random.default_rng(379)
    truth = {w:np.full((896, 16), i, np.uint8) for i, w in enumerate(("D", "A", "E"))}
    truth["F"], truth["G"] = (truth["D"].copy() for _ in range(2))
    truth["F"][:, :3] = 1
    truth["G"][:, 3:6] = 2
    slots = []
    key = {w:rng.integers(6, size=n, dtype=np.uint8) for w,n in V.S.ROWS.items()}
    for _ in range(6):
        slot = {w:(np.zeros(896), rng.integers(3, size=t.shape, dtype=np.uint8))
                for w,t in truth.items()}
        slot["Discs"] = np.zeros(1024), rng.integers(3, size=(1024, 2))
        ball = np.ones((1024, 2, 3), bool)
        ball[:, :, 1] = rng.integers(2, size=(1024, 2))
        ball[:, :, 2] = ~ball[:, :, 1]
        slot["Breakout"] = np.zeros(1024), ball
        slots.append(slot)
    old = V.S.table(slots, key, truth, {})["Key"]
    selected = {w:np.stack([s[w][1] for s in slots])[ids, np.arange(len(ids))]
                for w,ids in key.items()}
    assert V.scores(selected, key, truth) == old


def test_checkpoint_must_preserve_private_positions_and_frozen_reference(tmp_path):
    ids = np.arange(V.C.vectors.PRIVATE, dtype=np.int64)
    frozen = np.full(len(ids), 7, np.float32)
    values = np.zeros((5, len(ids)), np.float32)
    path = tmp_path/"500.npz"
    np.savez(path, indices=ids, values=values)
    found = V.predictors(path, ids, frozen)
    assert found.shape == (6, len(ids))
    np.testing.assert_array_equal(found[-1], frozen, strict=True)
    with pytest.raises(AssertionError):
        V.predictors(path, ids[::-1], frozen)
    values[4, -1] = np.nan
    np.savez(path, indices=ids, values=values)
    with pytest.raises(ValueError, match="private"):
        V.predictors(path, ids, frozen)


def test_policies_must_agree_on_every_open_readout(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "TICKS", (0, 500))
    records = {w+"_route":np.full((2, n), 5, np.uint8) for w,n in V.S.ROWS.items()}
    for name in V.ARMS:
        folder = tmp_path/name
        folder.mkdir()
        np.savez(folder/"selection.npz", ticks=[0, 500], **records)
    assert len(V.routes(tmp_path)) == 7
    records["G_route"][1, -1] = 4
    np.savez(tmp_path/"Keep"/"selection.npz", ticks=[0, 500], **records)
    with pytest.raises(AssertionError):
        V.routes(tmp_path)

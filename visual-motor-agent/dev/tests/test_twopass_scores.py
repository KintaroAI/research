"""Task 00457. Fixed clips for paired counts, stability, decisions and reference checks."""
import numpy as np
import pytest

import twopass_scores as scores


def end(n, continuous, strict=792):
    return dict(clips=792, exact_clips=n, history=dict(
        board=dict(endpoint=n, uninterrupted=continuous, initial=792, retained=n),
        strict_command=dict(uninterrupted=strict)))


def results(clean, noisy):
    return {"0": {"1000": clean}, "25": {"1000": noisy}}


def test_filter_and_usefulness_have_different_thresholds():
    prior = results(end(469, 459), end(421, 413))
    filtered = results(end(784, 784), end(784, 784))
    row = scores.decide(results(end(509, 459), end(461, 413)), prior, filtered)
    assert row["useful"] and not row["matches_filter"]
    assert row["conditions"]["0"]["gain"] == 40
    row = scores.decide(results(end(784, 784), end(784, 784)), prior, filtered)
    assert row["useful"] and row["matches_filter"]
    row = scores.decide(results(end(790, 783), end(790, 790)), prior, filtered)
    assert row["useful"] and not row["matches_filter"]


@pytest.mark.parametrize("noisy", [end(460, 413), end(461, 412), end(461, 413, 791)])
def test_missing_one_condition_prevents_usefulness(noisy):
    prior = results(end(469, 459), end(421, 413))
    filtered = results(end(784, 784), end(784, 784))
    assert not scores.decide(results(end(792, 792), noisy), prior, filtered)["useful"]


def test_error_delta_is_twice_minus_control():
    a = dict(clips=792, exact_clips=788, command_correct=0, false_positive=2,
             edge_mae=3.25, pixel_mae=1., board_mae=.375)
    b = dict(a, edge_mae=7.5, board_mae=.25)
    row = scores.quality(a, b)
    assert row["board_delta"] == .125 and row["pixel_delta"] == 0.
    assert row["edge_delta"] == -4.25 and row["exact_clips"] == 788
    assert row["command_correct"] == 0 and row["false_positive"] == 2


def test_paired_gains_keep_endpoint_and_uninterrupted_separate():
    new = np.array([[1, 1, 1, 1], [0, 1, 0, 1], [1, 1, 0, 1]], bool)
    old = np.array([[1, 1, 1, 1], [1, 0, 1, 1], [0, 0, 1, 1]], bool)
    rows = [dict(history=dict(board=scores.loop.history(x))) for x in (new, old)]
    counts = np.array([0, 0, 1, 1])
    p = scores.paired(new, old, counts, *rows)
    assert p["endpoint"]["win"] == 2 and p["endpoint"]["loss"] == 1
    assert p["uninterrupted"]["win"] == 1 and p["uninterrupted"]["loss"] == 1
    assert p["by_count"]["1"]["endpoint"]["both"] == 1
    with pytest.raises(ValueError):
        scores.paired(new, old, counts, *rows[::-1])


def test_reference_checks_archive_and_paired_inputs(tmp_path):
    import hashlib
    import json

    meta = tmp_path/"summary.json"
    meta.write_text(json.dumps(dict(number=440, threshold=114.375)))
    sample = tmp_path/"samples.npz"
    np.savez(sample, actions=np.array([b"U"], "S1"))
    manifest = tmp_path/"SHA256RESULT"
    manifest.write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n"
                                for f in (meta, sample)))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    different = dict(actions=np.array([b"D"], "S1"))
    with pytest.raises(AssertionError):
        scores.reference(tmp_path, digest, 440, different)
    with pytest.raises(ValueError, match="Wrong comparison"):
        scores.reference(tmp_path, digest, 441, different)
    meta.write_text("changed")
    with pytest.raises(ValueError, match="source manifest"):
        scores.reference(tmp_path, digest, 440, different)

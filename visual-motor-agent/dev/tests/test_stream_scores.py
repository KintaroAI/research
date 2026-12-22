"""Task 00285. Exact paired scores and deterministic publication."""
import json

import numpy as np
import pytest

from shift_data import render
import stream_scores as S


def pages(monkeypatch):
    ids = np.broadcast_to((np.arange(1536) % 2)[:, None], (1536, 16))
    frames = dict(R=render(ids), N=render(1-ids), S=render(2+ids))
    truth = {k: S.P._truth(x) for k, x in frames.items()}
    monkeypatch.setattr(S, "targets", lambda: truth)
    return frames


def test_order_pair_intersection_is_per_cell(monkeypatch):
    x = pages(monkeypatch)
    # S misses twice, but only one of its misses is new relative to R and N.
    x["R"][0, :16, :16] = x["R"][1, :16, :16]
    x["S"][1, :16, :16] = x["S"][0, :16, :16]
    x["N"][255, -16:, -16:] = x["N"][254, -16:, -16:]
    x["S"][256, :16, :16] = x["S"][257, :16, :16]
    row = S.recall(x)
    assert {k: v["hits"] for k, v in row["counts"].items()} == dict(
        R=12287, N=12287, S=12286, both=12286, all=12285)
    assert row["gaps"]["3"]["counts"]["all"] == dict(hits=2046, n=2048)
    assert row["gaps"]["4"]["both"] == 100
    assert row["gaps"]["4"]["all"] == 100*2047/2048
    assert row["all"] == 100*12285/12288


def test_blind_s_does_not_affect_two_rule_score(monkeypatch):
    x = pages(monkeypatch)
    x["S"] = np.repeat(x["S"][::2], 2, axis=0)
    row = S.recall(x)
    assert row["both"] == 100 and row["all"] == row["S"] == 0
    x["S"] = x["S"][:-1]
    with pytest.raises(ValueError, match="S forecasts"):
        S.recall(x)
    with pytest.raises(ValueError, match="forecasts"):
        S.score(x)


def test_true_rendered_stream_including_unseen_delays():
    import stream_data

    x = {k: np.concatenate([f[:, 6].copy() for _, f in stream_data.test(k)]) for k in S.RULES}
    assert S.recall(x)["all"] == 100
    x["S"][-256:] = x["R"][-256:]
    row = S.recall(x)
    assert row["both"] == row["gaps"]["12"]["all"] == 100
    assert row["gaps"]["16"]["all"] == 0
    assert row["counts"]["all"] == dict(hits=10240, n=12288)


def test_complete_archive_and_rerun(tmp_path, monkeypatch):
    folder = tmp_path/"pages"
    folder.mkdir()
    monkeypatch.setattr(S, "score", lambda p: {"all": int(p["x"]), "counts": {"all": {}}})
    with pytest.raises(ValueError, match="Missing"):
        S.tables(tmp_path)
    for i, name in enumerate(S.NAMES):
        np.savez(folder/(name+".npz"), x=i)
    first = S.tables(tmp_path)
    assert len(first) == 18 and list(first) == list(S.NAMES)
    assert S.tables(tmp_path) == first
    np.savez(folder/"Learned_0.npz", x=55)
    with pytest.raises(ValueError, match="Different archived"):
        S.tables(tmp_path)
    assert json.loads((tmp_path/"summary.json").read_text()) == first

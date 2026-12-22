"""Task 00286. Pair boundaries, shared observations and deterministic scores."""
import json

import numpy as np
import pytest

import hidden_scores as H
from shift_data import render


def fixture_pages(monkeypatch):
    ids = np.broadcast_to(np.arange(1536)[:, None] % 2, (1536, 16))
    x = dict(R=render(ids), N=render(1-ids), S=render(ids+2))
    truth = {k: H.P._truth(v) for k, v in x.items()}
    monkeypatch.setattr(H.S, "targets", lambda: truth)
    monkeypatch.setattr(H.P, "score", lambda _: {"counts": {}})
    return x | dict(A=None, D=None, O=None, Discs=None)


def test_only_first_pair_of_every_block_is_excluded(monkeypatch):
    x = fixture_pages(monkeypatch)
    # Invalidate one order for all 24 first pairs. Interior remains perfect.
    for i in range(0, 1536, 256):
        for j in (0, 40, 120, 176):
            x["N"][i+j] = x["N"][i+j+1]
    row = H.score(x)
    assert row["counts"]["all"] == dict(hits=11904, n=12288)
    assert row["interior"]["counts"]["all"] == dict(hits=11904, n=11904)
    assert row["interior"]["both"] == 100
    # A miss on the second pair counts. A second error on that cell under
    # another marker must not subtract it twice.
    for key in ("R", "S"):
        x[key][178, :16, :16] = x[key][179, :16, :16]
    row = H.score(x)
    assert row["counts"]["all"]["hits"] == 11903
    assert row["interior"]["counts"]["all"] == dict(hits=11903, n=11904)
    assert row["gaps"]["3"]["counts"]["all"]["hits"] == 1983
    assert row["gaps"]["16"]["counts"]["all"]["hits"] == 1984


def test_fixed_shared_predictions_cannot_pass(monkeypatch):
    x = fixture_pages(monkeypatch)
    x["N"] = x["R"].copy()
    row = H.score(x)
    assert row["R"] == row["interior"]["S"] == 100
    assert row["N"] == row["both"] == row["all"] == row["interior"]["all"] == 0


def test_publication_requires_all_four_conditions(tmp_path, monkeypatch):
    folder = tmp_path/"pages"
    folder.mkdir()
    monkeypatch.setattr(H, "score", lambda x: dict(all=int(x["v"]), counts={"all": {}},
                                                   interior={"all": 100}))
    with pytest.raises(ValueError, match="Missing"):
        H.tables(tmp_path)
    for i, name in enumerate(H.NAMES):
        np.savez(folder/(name+".npz"), v=i)
    first = H.tables(tmp_path)
    assert len(first) == 36 and H.tables(tmp_path) == first
    np.savez(folder/"Visible_0.npz", v=42)
    with pytest.raises(ValueError, match="Different archived"):
        H.tables(tmp_path)
    assert json.loads((tmp_path/"summary.json").read_text()) == first

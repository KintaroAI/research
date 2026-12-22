"""Scoring noisy and clean feedback against the same unperturbed labels."""
import json

import numpy as np
import pytest

import confirm_scores as C
from shift_data import render


def test_first_two_wrong_windows_lose_one_pair_but_twice_the_glyphs(monkeypatch):
    ids = np.broadcast_to(np.arange(1536)[:, None] % 2, (1536, 16))
    x = dict(R=render(ids), N=render(1-ids), S=render(ids+2))
    truth = {k: C.P._truth(pages) for k, pages in x.items()}
    monkeypatch.setattr(C.S, "targets", lambda: truth)
    monkeypatch.setattr(C.P, "score", lambda _: {"counts": {}})
    x.update(A=None, D=None, O=None, Discs=None)
    x["R"][0] = x["N"][0]
    first = C.score(x)
    x["R"][1] = x["N"][1]
    second = C.score(x)
    assert first["all"] == second["all"] == 100*12272/12288
    assert first["interior"]["all"] == second["interior"]["all"] == 100
    assert first["glyphs"]["counts"]["R"] == dict(hits=24560, n=24576)
    assert second["glyphs"]["counts"]["R"] == dict(hits=24544, n=24576)
    assert first["glyphs"]["N"] == second["glyphs"]["N"] == 100
    assert second["glyphs"]["R"] == 100*24544/24576


def test_all_feedback_variants_and_idempotent_publication(tmp_path, monkeypatch):
    folder = tmp_path/"pages"
    folder.mkdir()
    with pytest.raises(ValueError, match="Missing"):
        C.tables(tmp_path)
    for i, name in enumerate(C.NAMES):
        np.savez(folder/(name+".npz"), index=i)

    def score(data):
        return dict(all=int(data["index"]), interior=dict(all=0.), glyphs=dict(counts={}))

    monkeypatch.setattr(C, "score", score)
    first = C.tables(tmp_path)
    assert len(first) == 36 and first == C.tables(tmp_path)
    assert set(first) == {f"{a}{suffix}_{t}" for a in ("One", "Two")
                          for suffix in ("", "Noisy") for t in C.S.TIMES}
    np.savez(folder/"TwoNoisy_6000.npz", index=1000)
    with pytest.raises(ValueError, match="Different archived"):
        C.tables(tmp_path)
    assert json.loads((tmp_path/"summary.json").read_text()) == first

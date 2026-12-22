"""Synthetic CPU checks of the start optimizer, policy and prior controls."""
import json

import numpy as np
import pytest
import torch

import start_audit as A


def learned(steps):
    raw = torch.full((16, 32), steps/1000)
    return dict(start=raw.tanh(), learn=[raw, raw/2, raw.square(), torch.tensor(float(steps))])


def test_learned_start_is_distinct_from_inherited_branch_clock():
    zero = A.check_start("Learned", learned(0), 0, None)
    saved = learned(125)
    previous = A.check_start("Learned", saved, 125, zero)
    with pytest.raises(ValueError, match="clock"):
        A.check_start("Learned", saved, 127, zero)
    with pytest.raises(ValueError, match="did not update"):
        A.check_start("Learned", saved, 125, previous)
    saved["learn"][2][0, 0] = -1
    with pytest.raises(ValueError, match="Adam tensors"):
        A.check_start("Learned", saved, 125, zero)
    saved = learned(125)
    saved["start"][0, 1] += .01
    with pytest.raises(ValueError, match="tanh"):
        A.check_start("Learned", saved, 125, zero)
    initial = learned(0)
    initial["learn"][1][0, 0] = .001
    with pytest.raises(ValueError, match="start at zero"):
        A.check_start("Learned", initial, 0, None)


def test_fixed_states():
    initial = torch.zeros(16, 32)
    A.check_start("Zero", dict(start=initial, learn=None), 0, None)
    selected = dict(start=initial+.3, learn=None)
    state = A.check_start("Retrieved", selected, 0, None)
    A.check_start("Retrieved", selected, 125, state)
    with pytest.raises(ValueError, match="fixed state changed"):
        A.check_start("Retrieved", selected, 125, initial)
    with pytest.raises(ValueError, match="nonzero"):
        A.check_start("Zero", selected, 0, None)
    with pytest.raises(ValueError, match="unexpected state optimizer"):
        A.check_start("Retrieved", learned(0), 0, None)


def masks(out, previous):
    prior = {f"Reset_{t}": (np.arange(6400) >= 4864) & (t > 0) for t in A.TIMES}
    current = {name: prior[f"Reset_{t}"].copy() for name, t in A.ROWS.items()}
    np.savez(previous/"routes.npz", **prior)
    np.savez(out/"routes.npz", **current)
    return prior, current


def test_routes_include_evaluation_only_controls(tmp_path):
    previous = tmp_path/"previous"
    previous.mkdir()
    prior, current = masks(tmp_path, previous)
    A.routes(tmp_path, previous)
    current["RetrievedZero_24000"][-1] = False
    np.savez(tmp_path/"routes.npz", **current)
    with pytest.raises(ValueError, match="RetrievedZero_24000 selector differs"):
        A.routes(tmp_path, previous)
    current["Familiar_0"][-1] = prior["Reset_0"][-1] = True
    np.savez(previous/"routes.npz", **prior)
    np.savez(tmp_path/"routes.npz", **current)
    with pytest.raises(ValueError, match="Familiar_0 N misrouted"):
        A.routes(tmp_path, previous)


def test_protection_includes_second_horizon_and_n_at_zero():
    old = {k: np.zeros(shape, np.uint8) for k, shape in A.VIEWS.items()}
    pages = {k: v.copy() for k, v in old.items()}
    pages["N"][0] = 5
    A.check_pixels("LearnedZero_24000", pages, old, None)
    with pytest.raises(ValueError, match="N protected"):
        A.check_pixels("Retrieved_0", pages, old, None)
    with pytest.raises(ValueError, match="N differs"):
        A.check_pixels("Familiar_500", pages, old, old)
    pages["A"][0, 1] = 8
    with pytest.raises(ValueError, match="A protected"):
        A.check_pixels("Zero_500", pages, old, None)


def test_threshold_timing_and_score_drift(tmp_path, monkeypatch, capsys):
    previous = tmp_path/"previous"
    previous.mkdir()
    masks(tmp_path, previous)
    folder = tmp_path/"pages"
    folder.mkdir()
    for name in A.ROWS:
        (folder/(name+".npz")).touch()

    def pages(folder, name):
        return {k: np.array([int(k == "N" and name == "Learned_500")]) for k in A.VIEWS}

    def score(p, labels):
        def counts(hits):
            return dict(counts=dict(both=dict(hits=hits, n=100)))
        return counts(95 if p["N"][0] else 0) | dict(gaps={"12":counts(90), "16":counts(90)})

    monkeypatch.setattr(A, "read_pages", pages)
    monkeypatch.setattr(A, "scores", score)
    ref = {f"Reset_{t}": score(pages(previous, ""), {}) for t in A.TIMES}
    result = {k: score(pages(tmp_path, k), {}) for k in A.ROWS}
    (previous/"summary.json").write_text(json.dumps(ref))
    (tmp_path/"summary.json").write_text(json.dumps(result))
    A.forecasts(tmp_path, tmp_path, previous, {})
    assert "Learned passing saves [500] first 500 final False" in capsys.readouterr().out
    result["LearnedZero_24000"] = result["Learned_500"]
    (tmp_path/"summary.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="LearnedZero_24000 scores differ"):
        A.forecasts(tmp_path, tmp_path, previous, {})

"""Synthetic CPU checks of the two crossed interventions and their controls."""
import json

import numpy as np
import pytest

import reset_audit as A


def masks(out, previous):
    prior = {f"Learned_{t}": (np.arange(6400) >= 4864) & (t > 0) for t in A.TIMES}
    current = {name: prior[f"Learned_{t}"].copy() for name, t in A.ROWS.items()}
    np.savez(previous/"routes.npz", **prior)
    np.savez(out/"routes.npz", **current)
    return prior, current


def test_route_errors_even_if_matching_previous(tmp_path):
    previous = tmp_path/"previous"
    previous.mkdir()
    prior, current = masks(tmp_path, previous)
    A.routes(tmp_path, previous)
    current["Only_24000"][-1] = False
    np.savez(tmp_path/"routes.npz", **current)
    with pytest.raises(ValueError, match="Only_24000 selector differs"):
        A.routes(tmp_path, previous)
    current["Base_0"][-1] = prior["Learned_0"][-1] = True
    np.savez(previous/"routes.npz", **prior)
    np.savez(tmp_path/"routes.npz", **current)
    with pytest.raises(ValueError, match="Base_0 N misrouted"):
        A.routes(tmp_path, previous)


@pytest.mark.parametrize("name", ["Only_24000", "Off_24000", "Reset_500"])
def test_only_n_can_change_after_recruitment(name):
    old = {k: np.zeros(shape, np.uint8) for k, shape in A.VIEWS.items()}
    pages = {k: v.copy() for k, v in old.items()}
    pages["N"][0] = 5
    A.check_pixels(name, pages, old)
    with pytest.raises(ValueError, match="N protected"):
        A.check_pixels("Reset_0", pages, old)
    with pytest.raises(ValueError, match="N differs"):
        A.check_pixels("Base_500", pages, old, old)
    pages["D"][0, 1] = 8
    with pytest.raises(ValueError, match="D protected"):
        A.check_pixels(name, pages, old)


def test_recount_regression_and_missing_control(tmp_path, monkeypatch, capsys):
    previous = tmp_path/"previous"
    previous.mkdir()
    masks(tmp_path, previous)
    folder = tmp_path/"pages"
    folder.mkdir()
    for name in A.ROWS:
        (folder/(name+".npz")).touch()

    def pages(folder, name):
        return {k: np.array([int(k == "N" and name == "Reset_500")]) for k in A.VIEWS}

    def score(p, labels):
        def counts(hits):
            return dict(counts=dict(both=dict(hits=hits, n=100)))
        return counts(95 if p["N"][0] else 0) | dict(gaps={"12":counts(90), "16":counts(90)})

    monkeypatch.setattr(A, "read_pages", pages)
    monkeypatch.setattr(A, "scores", score)
    ref = {f"Learned_{t}": score(pages(previous, ""), {}) for t in A.TIMES}
    result = {k: score(pages(tmp_path, k), {}) for k in A.ROWS}
    (previous/"summary.json").write_text(json.dumps(ref))
    (tmp_path/"summary.json").write_text(json.dumps(result))
    A.forecasts(tmp_path, tmp_path, previous, {})
    assert "Reset first pass 500 final pass False" in capsys.readouterr().out
    result["Off_24000"] = result["Reset_500"]
    (tmp_path/"summary.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Off_24000 scores differ"):
        A.forecasts(tmp_path, tmp_path, previous, {})
    (folder/"Only_24000.npz").unlink()
    with pytest.raises(ValueError, match="Missing or unexpected"):
        A.forecasts(tmp_path, tmp_path, previous, {})

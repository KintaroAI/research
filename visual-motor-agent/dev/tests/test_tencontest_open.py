"""Independent checks of the vm391 open recount, including altered report entries."""
import json

import numpy as np
import pytest

import tencontest_open as O


def test_all_pairs_of_byte_values():
    x = np.arange(256, dtype=np.uint8)
    actual = O.combine(x[:, None], x)
    expected = np.rint((x[:, None].astype(float)+x)/2).astype(np.uint8)
    np.testing.assert_array_equal(actual, expected, strict=True)


def test_observed_cost_is_checked_before_comparison(tmp_path, monkeypatch):
    monkeypatch.setattr(O, "SIZES", {"A": 3})
    path = tmp_path/"raw.npz"
    pic = np.zeros((3, 64, 64), np.uint8)
    for bad in (-1., np.nan, np.inf):
        np.savez(path, A_loss=np.array([0, bad, 1], np.float32), A_pixels=pic)
        with pytest.raises(ValueError, match="MSE"):
            O.read(path)
    np.savez(path, A_loss=np.zeros(3, np.float32), A_pixels=pic[:2])
    with pytest.raises(ValueError, match="forecast"):
        O.read(path)


def counts(i):
    result = {"A": np.full(896, i)}
    for k, n in {"food": 2048, "poison": 2048, "ball": 1005, "paddle": 1024}.items():
        eligible = np.full(1024, 2 if n == 2048 else 1)
        eligible[n:] = 0
        hits = eligible * (i == 2)
        result[k] = np.column_stack((eligible, hits, eligible-hits))
    return result


def test_per_history_route_includes_displaced_and_ineligible_targets():
    losses = [{w: np.ones(n, np.float32) for w, n in O.SIZES.items()} for _ in range(10)]
    losses[2]["Breakout"][::2] = 0
    losses[9]["Breakout"][::2] = 0
    losses[3]["A"][:448] = 0
    losses[2]["Discs"][:] = 0
    rows = [counts(i) for i in range(10)]
    rows[0]["ball"][1, 2] = 0
    result = O.routed(losses, rows)
    assert result["counts"]["ball"] == dict(n=1005, hits=503, misses=501)
    assert result["counts"]["food"] == dict(n=2048, hits=2048, misses=0)
    assert result["counts"]["A"] == dict(n=14336, hits=448*3)
    assert result["choice"]["Breakout"] == [512, 0, 512]+[0]*7


def test_reject_changed_report_entries(tmp_path, monkeypatch):
    folder = tmp_path/"Cold"
    folder.mkdir()
    state = dict(weights=[f"{i:064x}" for i in range(10)], active=[1, 2])
    (folder/"state_6000.json").write_text(json.dumps(state))

    def fake_read(path):
        i = int(path.stem, 16)
        losses = {k: np.full(n, abs(i-3), np.float32) for k, n in O.SIZES.items()}
        return losses, {w: np.array([i], np.uint8) for w in O.SIZES}

    monkeypatch.setattr(O, "questions", lambda: (None, {"A": [0]}))
    monkeypatch.setattr(O, "read", fake_read)
    monkeypatch.setattr(O, "decode", lambda x, _: counts(int(x["A"][0])))
    scores = [O.score(counts(i)) for i in range(10)]
    choices = {k: [0, 0, 0, n]+[0]*6 for k, n in O.SIZES.items()}
    valid = dict(tick=6000, active=[1, 2], forced=scores, Copy=scores[0], Pair=scores[2],
                 Auto=dict(**scores[3], choice=choices), Best=dict(A=9, **dict.fromkeys(O.OBJECTS, 2)))
    path = folder/"test_6000.json"
    path.write_text(json.dumps(valid))
    assert O.audit(tmp_path, (6000,), workers=1) == {6000: valid}
    for field in ("Pair", "Copy", "forced", "Auto", "Best"):
        altered = json.loads(json.dumps(valid))
        if field == "Auto":
            altered[field]["choice"]["A"].reverse()
        elif field == "Best":
            altered[field]["ball"] = 1
        elif field == "forced":
            altered[field][9]["counts"]["ball"]["misses"] = 0
        else:
            altered[field]["pct"]["food"] += 1
        path.write_text(json.dumps(altered))
        with pytest.raises(ValueError, match=field):
            O.audit(tmp_path, (6000,), workers=1)

"""Synthetic records for resumed-game identity, pairing and late-check decisions."""
import hashlib
import json

import numpy as np
import pytest

import cursormillion_scores as score


def test_early_crossing_then_drop_and_strict_late_cutoffs():
    def evaluate(a, b, c):
        ticks = (100000, 125000, 900000, 1000000, 1100000)
        rows = {str(t): {"held": {"hit": n}}
                for t, n in zip(ticks, (138, 144, a, b, c), strict=True)}
        return score.summarize(96, ticks, rows, {})

    row = evaluate(18, 143, 144)
    assert row["first80"] == 125000 and row["strong"] and not row["sustained"]
    assert evaluate(0, 144, 144)["sustained"]
    assert not evaluate(0, 144, 143)["strong"]
    assert evaluate(17, 0, 17)["failed"]
    for values in [(18, 1, 0), (0, 18, 0), (0, 0, 18)]:
        assert not evaluate(*values)["failed"]


def test_opening_counts_held_only_and_rejects_wrong_tie_action():
    squares = np.zeros((396, 1, 4, 5, 1, 1), np.uint8)
    squares[:177, 0, :, 2] = 100
    squares[177, 0, :, 0] = 100
    squares[178, 0, :, 1:3] = 150
    squares[179:, 0, :, 4] = 200
    actions = np.array([b"L"]*177+[b"U", b"?"]+[b"C"]*217)[:, None]
    data = dict(squares=squares, actions=actions)
    assert score.opening(data) == {"U": 1, "D": 0, "L": 177, "R": 0, "C": 1, "?": 1}
    actions[178, 0] = b"L"
    with pytest.raises(AssertionError):
        score.opening(data)


@pytest.fixture
def games(monkeypatch, tmp_path):
    out, widths = tmp_path/"out", tmp_path/"widths"
    monkeypatch.setattr(score, "TICKS", (100000, 900000, 1000000, 1100000))
    monkeypatch.setattr(score.prior, "inputs", lambda _: ())
    monkeypatch.setattr(score.prior, "parameters", lambda w: w)
    monkeypatch.setattr(score.prior.squares, "recount",
                        lambda data: {"held": {"hit": int((data["hit"][:180, 0] > 0).sum()),
                                              "second": 0}})
    old = {}
    for w in score.prior.WIDTHS:
        arm = f"W{w}"
        for root in (widths, out):
            folder = root/arm
            for part in ("forecasts", "weights"):
                (folder/part).mkdir(parents=True)
            for t in ((100000,) if root == widths else score.TICKS):
                x = np.full(w, t, np.float32)
                np.save(folder/"weights"/f"{t}.npy", x)
                state = dict(tick=t, sha256=hashlib.sha256(x).hexdigest())
                (folder/f"state_{t}.json").write_text(json.dumps(state))
                n = w//2 if t == 100000 else 144
                hit = np.zeros((180, 2), np.int16)
                start = 0 if t == 100000 else 2
                hit[start:start+n, 0] = 3
                squares = np.zeros((180, 1, 4, 5, 1, 1), np.uint8)
                squares[:, 0, :, 0] = w
                data = dict(squares=squares, actions=np.full((180, 1), b"U"), hit=hit)
                np.savez(folder/"forecasts"/f"{t}.npz", **data)
                scores = dict(held=dict(hit=n, second=0))
                (folder/f"test_{t}.json").write_text(json.dumps(dict(**state, **scores)))
                if root == widths:
                    old[arm] = dict(scores={"100000": scores})
    (widths/"summary.json").write_text(json.dumps(dict(number=417, ticks=[100000], arms=old)))
    files = {str(p.relative_to(widths)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in widths.rglob("*") if p.is_file()}
    monkeypatch.setattr(score, "manifest", lambda *_: files)
    return out, tmp_path, widths


def test_partial_then_complete_pair_with_own_start(games, capsys):
    score.run(*games, partial=900000)
    early = json.loads(capsys.readouterr().out)
    assert early["ticks"] == [100000, 900000] and not (games[0]/"summary.json").exists()
    assert all(a["first80"] == 900000 and a["strong"] is None for a in early["arms"].values())
    score.run(*games)
    final = json.loads((games[0]/"summary.json").read_text())
    assert final["number"] == 418 and len(final["arms"]) == 6
    assert final["paired"]["W4"]["1100000"] == dict(gained=144, lost=2, both=0, neither=34)
    assert final["paired"]["W192"]["1100000"] == dict(gained=50, lost=2, both=94, neither=34)
    assert final["arms"]["W48"]["sustained"]
    assert final["arms"]["W24"]["opening"]["100000"]["U"] == 180


def test_equal_counts_do_not_excuse_different_resume_pixels(games):
    path = games[0]/"W96"/"forecasts"/"100000.npz"
    with np.load(path) as f:
        data = dict(f)
    data["squares"][0, 0, 0, 0] += 1
    np.savez(path, **data)
    with pytest.raises(AssertionError):
        score.run(*games, partial=100000)

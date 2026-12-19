"""Task 00210. Exercise both visit orders, archive checks and the fixed comparisons."""
from itertools import product
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
import returns_eval as R


MARKS = {d: {name: f"{d}-{name}" for name in R.E.EXAMS} for d in R.E.DOMAINS}


def test_all_recordings_are_distinct_and_only_return_has_later_scores(tmp_path):
    paths = set()
    for arm, block in R.BLOCKS.items():
        ends = (160000, 200000, 240000)
        if arm == "Return":
            ends += (480000, 720000, 920000, 960000, 1000000)
        for seed, order in ((1, ("court", "discs")), (2, ("discs", "court"))):
            series = list(R.snapshots(arm, seed))
            assert [t for _, _, t in series] == [t for c in ends for t in (c-block, c)]
            for cycle, last, step in series:
                assert last == order[(step // block - 1) % 2]
                for view, d in product(R.views(arm), order):
                    for path, m in R.records(tmp_path, arm, seed, view, cycle, last, d, MARKS):
                        assert m["exposure"] == block * ((step // block + (d == order[0])) // 2)
                        assert m["frames"] == MARKS[d][path.parent.name]
                        assert m["seed"] in (1001, 3001, 3002, 3003)
                        assert path not in paths
                        paths.add(path)
    assert len(paths) == 4032
    with pytest.raises(ValueError):
        R.step_at("Feedback", 1, 480000, "court")
    with pytest.raises(ValueError):
        R.adapter(tmp_path, "Feedback", 1, "H1000", 240000)
    with pytest.raises(SystemExit):
        R.main(["--out", str(tmp_path), "--arm", "Feedback", "--view", "H7000", "--seed", "1"])


@pytest.mark.parametrize("status", ["0", "1"])
def test_follow_does_not_hang_after_exit(tmp_path, status):
    (tmp_path / "Return_s1.status").write_text(status)
    with pytest.raises(RuntimeError, match="missing .*ckpt_00158000.pt"):
        R.evaluate(tmp_path, "Return", 1, "Live", MARKS, follow=True)


def synthetic():
    data = {"ticks": R.TICKS}
    for arm in R.BLOCKS:
        data[f"cycles_{arm}"] = R.cycles(arm)
        shape = (4, 2, len(R.cycles(arm)), 3)
        for view, last, domain in product(R.views(arm), R.E.DOMAINS, R.E.DOMAINS):
            prefix = f"{arm}_{view}_{last}_{domain}_"
            data[prefix+"n"] = np.full(shape, 200)
            for f in (*R.E.KINDS[domain], "lost", "second_lost", "rmse"):
                data[prefix+f] = np.full(shape, .25)
            if domain == "discs":
                data[prefix+"centre"] = np.full(shape, .25)
                data[prefix+"area"] = np.full(shape, np.nan)
    return data


def test_decisions_use_matched_early_and_late_phases(tmp_path, monkeypatch, capsys):
    data = synthetic()
    # An isolated 9-point gain gives exactly the 3-point threshold. Ignore middle cycles.
    data["Return_H7000_discs_court_ball"][:, :, 3:5, 1] = .00
    data["Return_H7000_discs_court_ball"][:3, :, 5, 1] = .34
    data["Return_H2000_discs_court_ball"][:, :, -3:, 1] = .40
    # A large difference in two distinct sets of three recordings is inconclusive.
    data["B250_Live_discs_court_ball"][:3, 0, :, 1] = .60
    data["B250_Live_discs_court_ball"][1:, 1, :, 1] = .60
    data["Feedback_H3000_court_discs_food"][..., 1] = .28
    data["Feedback_Live_court_court_ball"][..., 1] = .50
    data["Feedback_Live_court_discs_centre"][..., 1] = .50
    data["Feedback_Live_court_discs_food"][..., 0] = .50
    monkeypatch.setattr(R, "collect", lambda *args: data)
    monkeypatch.setattr(R, "marks", lambda path: MARKS)
    R.main(["--out", str(tmp_path), "--summary"])
    tables = capsys.readouterr().out
    assert "| Return | H7000 | discs | 1 | 920000 | 0.3175 |" in tables
    assert "| Return | H7000 | discs | 1 | late | 16 | 0.2725 |" in tables
    result = json.loads((tmp_path / "decisions.json").read_text())
    with np.load(tmp_path / "worlds.npz") as f:
        np.testing.assert_array_equal(f["cycles_Return"], R.cycles("Return"))
        assert f["B1000_Live_court_discs_food"].shape == (4, 2, 3, 3)
    assert len(result["comparisons"]) == 1332 and len(result["retention"]) == 74
    pair = "Return H7000 late minus Return H7000 early"
    row = result["comparisons"][pair + " after discs court ball +16"]
    assert result["persistence"] and result["retention"][pair]
    assert row["endpoint"] == "unresolved" and row["omissions"] == ["unresolved", "ahead", "ahead"]
    assert result["retention"]["Return H2000 late minus Return H7000 late"]
    assert not result["retention"]["Return H2000 early minus Return H1000 early"]
    assert not result["retention"]["B250 Live early minus Return Live early"]
    assert result["retention"]["Feedback H3000 early minus Return H3000 early"]
    assert not result["feedback"]
    saved = result["scores"]["Return_H7000_discs_court_ball"]
    np.testing.assert_allclose(saved["late"], [[.25, .2725, .25]] * 2)
    assert saved["early"] == [[.25]*3]*2 and len(saved["cycles"][0]) == 8
    assert result["scores"]["B500_H3000_court_discs_area"]["early"][0][0] is None


def test_persistence_requires_old_ball_gain_and_no_deficit():
    data = synthetic()
    data["Return_H7000_court_discs_food"][:, :, -3:, 1] = .50
    data["Feedback_Live_discs_court_ball"][..., 1] = .28
    rows = R.decisions(data)
    assert rows["retention"]["Return H7000 late minus Return H7000 early"]
    assert not rows["persistence"] and rows["feedback"]
    data["Return_H7000_discs_court_ball"][:, :, -3:, 1] = .50
    data["Return_H7000_court_court_ball"][:, :, -3:, 1] = .22
    data["Feedback_Live_discs_discs_food"][..., 1] = .22
    rows = R.decisions(data)
    assert not rows["persistence"] and not rows["feedback"]
    data["Return_H7000_discs_court_n"][0, 0, -1, 1] = 100
    with pytest.raises(AssertionError):
        R.decisions(data)


def test_score_and_resume_both_phase_orders(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "BLOCKS", {"Feedback": 2000})
    cfg = dict(R.E.L.DEFAULT, clip=4, joint=1, wide=1, window=32, block=8, tokens=16, size=64)
    config = dict(model=cfg, env=R.env("discs"), court=R.env("court"), online=dict(steps=240000, batch=8, watch=1))
    for seed, first in ((1, "court"), (2, "discs")):
        run = tmp_path / f"Feedback_s{seed}"
        run.mkdir()
        info = dict(arm="Feedback", seed=seed, first=first, kind="latent", block=2000,
                    views=["Live", "H3000"], config=config, feedback=dict(transfer=3000, decay=7000))
        (run / "info.json").write_text(json.dumps(info))
    scored = []

    def latent(path, step, device):
        assert path.name in ("Live", "H3000") and device == "cpu"
        return SimpleNamespace(step=step, model=SimpleNamespace(cfg=cfg), close=lambda: None)

    def exam_for(env, name):
        d = "court" if env["kind"] == "breakout" else "discs"
        return SimpleNamespace(domain=d, name=name, regular=lambda: (np.zeros(256),))

    def score(model, exam):
        scored.append(model.step)
        d = exam.domain
        kinds = np.repeat(R.E.KINDS[d], 2 if d == "discs" else 1)
        dist = np.full((len(kinds), 256, 3), 3.)
        dist[:, :model.step//1000, :] = 2.
        raw = dict(kinds=kinds, dist=dist, found=np.isfinite(dist), ticks=R.TICKS, sq=np.zeros((256, 3)),
                   e=np.repeat(np.arange(16), 16), s=np.tile(R.E.W.STARTS, 16))
        if d == "discs":
            raw.update(cdist=dist, cfound=raw["found"], area=np.ones_like(dist))
        return raw

    monkeypatch.setattr(R.E.L, "Latent", latent)
    monkeypatch.setattr(R.E, "exam_for", exam_for)
    monkeypatch.setattr(R.E, "fingerprint", lambda x: MARKS[x.domain][x.name])
    monkeypatch.setattr(R, "score", score)
    for seed, view in product((1, 2, 1), R.views("Feedback")):
        R.evaluate(tmp_path, "Feedback", seed, view, MARKS)
    assert len(scored) == 192
    data = R.collect(tmp_path, MARKS)
    np.testing.assert_array_equal(data["Feedback_Live_discs_court_ball"][0, :, -1, 1], [240/256, 238/256])
    path = tmp_path / "exams/court/work/Feedback_s1_Live_158000.npz"
    path.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="damaged"):
        R.collect(tmp_path, MARKS)
    R.evaluate(tmp_path, "Feedback", 1, "Live", MARKS)
    assert len(scored) == 193 and scored[-1] == 158000

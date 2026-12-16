"""CPU stand-ins for the scripted court recount, without training or recorded runs."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import court_check as Q


def test_sources_and_exits(tmp_path):
    assert Q.settings("Single") == ("Single", *Q.settings("Eight")[1:])
    assert Q.settings("Single")[3]["two_blocks"] == 0
    assert Q.settings("QuadSecond")[:3] == ("Quad", "refine_wm", 2)
    reference = tmp_path / "exp_00170" / "Sequence_s2"
    reference.mkdir(parents=True)
    link = tmp_path / "Single_s2"
    link.symlink_to(reference)
    assert Q.single_source(link, tmp_path, 2) == reference
    with pytest.raises(ValueError):
        Q.single_source(link, tmp_path, 1)
    other = tmp_path / "another" / "Sequence_s2"
    other.mkdir(parents=True)
    link.unlink()
    link.symlink_to(other)
    with pytest.raises(ValueError):
        Q.single_source(link, tmp_path, 2)
    with pytest.raises(ValueError, match="outside Single"):
        Q.recount({"Single": tmp_path}, None, [130000], {})


def test_training_records_with_stub_weights(tmp_path, monkeypatch):
    class Stub(torch.nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.eye, self.hand, self.predictor = (torch.nn.Linear(1, 1) for _ in range(3))

    monkeypatch.setattr(Q.L, "Model", Stub)
    env = json.loads((Path(__file__).parents[1] / "configs/W1_breakout.json").read_text())["env"]
    roots = {"Eight": tmp_path, "Four": tmp_path}
    rows = "".join(json.dumps(dict(step=step, pred_copy=3, pred_mean=4)) + "\n"
                   for step in range(1000, 60001, 1000))
    for seed in (1, 2):
        for arm in roots:
            run = tmp_path / f"{arm}_s{seed}"
            run.mkdir()
            cfg = Q.settings(arm)[3]
            config = dict(model=cfg, env=env, online=dict(steps=60000, batch=8, watch=1))
            info = dict(config=config, seed=seed, params=dict(eye=2, hand=2, predictor=2))
            (run / "info.json").write_text(json.dumps(info))
            (run / "metrics.jsonl").write_text(rows)
            run.with_suffix(".status").write_text("0\n")
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                state = Stub(cfg).state_dict()
            first = run / "ckpt_00000000.pt"
            torch.save(dict(state=state, cfg=cfg), first)
            for step in Q.F.STEPS:
                (run / f"ckpt_{step:08d}.pt").hardlink_to(first)
            (run / "ckpt_final.pt").hardlink_to(first)
    assert Q.training(roots, None) == env
    path = tmp_path / "Four_s1"
    (path / "metrics.jsonl").write_text(rows.replace('"pred_copy": 3', '"pred_copy": 5'))
    with pytest.raises(AssertionError):
        Q.training(roots, None)
    (path / "metrics.jsonl").write_text(rows)
    (path / "ckpt_00035000.pt").unlink()
    with pytest.raises(ValueError, match="checkpoint"):
        Q.training(roots, None)


def test_sequence_cumulative_copy_uses_only_the_court_prefix(tmp_path):
    steps = np.arange(1000, 240001, 1000)
    court = np.minimum(steps, 120000)
    # The first 999 predictions have error 2, the next 1,000 have error 3, and so on.
    end = court - 1
    stream = [(k + 2, 1) for k in range(120)]
    totals = np.cumsum(np.diff(end[:120], prepend=0) * np.array(stream)[:, 0])
    rows = [dict(step=int(step), court=dict(ticks=int(t), pred_copy=totals[t // 1000 - 1] / (t - 1)),
                 discs=dict(ticks=int(step - t))) for step, t in zip(steps, court)]
    path = tmp_path / "metrics.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    Q.check_prefix(tmp_path, stream)
    with pytest.raises(AssertionError):
        Q.check_prefix(tmp_path, stream[::-1])
    rows[119]["discs"]["ticks"] = 1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(AssertionError):
        Q.check_prefix(tmp_path, stream)


def test_whole_ball_for_line_requires_both_observations():
    e, s = np.arange(3), np.full(3, 100)
    state = dict(ball=np.zeros((3, 201, 2)), paddle=np.ones((3, 201)), live=np.ones((3, 201), bool))
    state["live"][0, 99] = False
    state["ball"][1, 100, 1] = 62.6  # Renders at y=63, clipping the second row.
    state["ball"][2, 108, 1] = 63
    state["ball"][2, 99, 0] = 1.4
    state["ball"][2, 100, 0] = 2.4
    state["ball"][2, 116, 0] = 17.25
    exam = SimpleNamespace(regular=lambda: (e, s), state=state, cfg=SimpleNamespace(ball=2), S=64)
    fixed = Q.fixed_inputs(exam)
    np.testing.assert_array_equal(fixed["available"][0, :, 0], [True, True, False])
    assert np.isnan(fixed["line_dist"][0, :, 0]).all()
    np.testing.assert_array_equal(np.isfinite(fixed["line_dist"][0, :, 1]), [False, False, True])
    assert np.isfinite(fixed["line_dist"][1]).all()
    assert fixed["truth"][0, 2, 1, 0] == 17.25
    assert fixed["line_dist"][0, 2, 1] == .75


def record():
    # The first ball is absent. The second is missed, despite a zero candidate distance.
    d = np.array([[np.nan, 0., 2., 3.], [1., 0., 1., 4.]])[..., None]
    found = np.array([[False, False, True, True], [True, False, True, True]])[..., None]
    line = d.copy()
    line[0, 1] = np.nan
    a = dict(kinds=np.array(["ball", "paddle"]), available=np.isfinite(d), dist=d, found=found,
             zero_dist=d.copy(), zero_found=found.copy(), line_dist=line,
             sq=np.full((4, 1), 4096), zero_sq=np.full((4, 1), 16384), rmse=np.ones((4, 1)),
             unique=np.array(3), spread=np.array(1.5))
    meta = dict(activity=dict(unique=3, spread=1.5), next=dict(copy_rmse=2, rmse=1, skill=.75),
                held=dict(ball=[1/3], paddle=[.5]))
    return a, meta


def test_available_targets_are_the_denominator():
    a, meta = record()
    row = Q.measure(a, meta, 2)
    for field in ("ball", "still", "lost"):
        assert row[field] == [1/3]
    assert row["paddle"] == row["still_paddle"] == row["line"] == [.5]
    assert row["second_lost"] == [.25] and row["line_paddle"] == [.75]
    assert row["n"].item() == 3 and row["line_n"].item() == 2
    assert row["rmse"] == [1.] and row["still_rmse"] == [2.] and row["skill"] == .75
    a["zero_found"][0, 0] = True
    with pytest.raises(ValueError):
        Q.measure(a, meta, 2)
    a["zero_found"][0, 0] = False
    a["dist"][0, 1] = np.nan
    with pytest.raises(AssertionError):
        Q.measure(a, meta, 2)


def test_record_identity_hash_and_availability(tmp_path):
    a, meta = record()
    path = tmp_path / "QuadSecond_s1_60000"
    np.savez(path.with_suffix(".npz"), **a)
    expected = dict(run="Quad_s1", domain="court", passes=2)
    sha = hashlib.sha256(path.with_suffix(".npz").read_bytes()).hexdigest()
    path.with_suffix(".json").write_text(json.dumps(dict(meta, **expected, sha256=sha)))
    fixed = dict(available=a["available"])
    Q.read(path, expected, fixed, 2)
    with pytest.raises(AssertionError):
        Q.read(path, dict(expected, passes=4), fixed, 2)
    with pytest.raises(AssertionError):
        Q.read(path, expected, dict(available=~fixed["available"]), 2)
    path.with_suffix(".npz").write_bytes(b"corrupt")
    with pytest.raises(AssertionError):
        Q.read(path, expected, fixed, 2)


def test_exact_decisions_with_variable_denominators():
    n = np.array([[250, 250], [249, 251], [251, 252], [256, 256]])
    hits = {arm: np.zeros((4, 2, 12, 2), dtype=int) for arm in ("Fine", "Eight")}
    # 45/1500 hits the threshold exactly. 45/1506 misses despite rounding to 3.0%.
    hits["Fine"][:, :, 6, :] = 45
    hits["Fine"][3, :, 6, :] = 47
    hits["Eight"][:, :, :6] = 200
    decisions = {}
    for j, h in enumerate((8, 16)):
        delta = hits["Fine"][:, :, 6, j] / (6 * n[:, j, None])
        outcome = "ahead" if j == 0 else "unresolved"
        decisions[f"Fine minus Eight ball +{h}"] = dict(
            delta=delta.tolist(), mean=delta.mean(0).tolist(), verdict=outcome,
            omissions=["unresolved"] + ["ahead"] * 5)
    Q.compare(hits, n, ["Fine:Eight"], decisions)
    assert Q.verdict(-hits["Fine"][:, :, -6:, 0], n[:, :1]) == "behind"
    decisions["Fine minus Eight ball +8"]["omissions"].reverse()
    with pytest.raises(AssertionError):
        Q.compare(hits, n, ["Fine:Eight"], decisions)

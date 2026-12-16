"""Fixed perturbations of the initial observed history, shared across runs."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV))
import latent_wm as L
import regular_probe as P
import regular_wm as R
import wm_measures as W

SMALL = dict(window=32, block=8, wide=1, tokens=16, clip=4, joint=1,
             depth=4, d_model=32, layers=2, heads=2)


def test_fixed_draws_ignore_global_rng_and_vary_by_exam():
    before = torch.get_rng_state()
    first = P.fixed_draws(1001, 7)
    assert torch.equal(before, torch.get_rng_state())
    torch.manual_seed(12)
    second = P.fixed_draws(1001, 7)
    other = P.fixed_draws(3002, 7)
    assert first["clean"] is None
    for key, channels in (("mask", 1), ("jitter", 64)):
        assert first[key].shape == (7, 6, channels, 4, 4)
        assert torch.equal(first[key], second[key])
        assert not torch.equal(first[key], other[key])


@pytest.mark.parametrize("method", ["Eight", "Mask", "Jitter"])
@torch.inference_mode()
def test_probe_matches_manual_rollout_and_full_project_reader(method, monkeypatch):
    torch.manual_seed(5)
    m = L.Model(SMALL) if method == "Eight" else R.Model(dict(SMALL, perturb=method.lower()))
    torch.nn.init.normal_(m.predictor.out.weight, std=.1)
    m.eval()
    env = json.loads((DEV / "configs/W1_discs.json").read_text())["env"]
    exam = W.Exam(env, seed=1001, copies=2, ticks=140, starts=(63, 101))
    e, s = exam.regular()
    x = torch.from_numpy(exam.frames[e[:, None], s[:, None] + np.arange(-23, 1)])
    z = m.codes(x)
    draws = P.fixed_draws(exam.seed, len(e))

    def reject_redraw(*args, **kwargs):
        pytest.fail("Do not redraw after the initial context")

    monkeypatch.setattr(R, "draw", reject_redraw)
    seen = []
    original = m.block_codes

    def record(past, *args):
        seen.append(past.clone())
        return original(past, *args)

    monkeypatch.setattr(m, "block_codes", record)
    selected = P.forecasts(m, exam, draws, batch=2)
    monkeypatch.setattr(m, "block_codes", original)
    assert len(seen) == 12
    for c, observed in enumerate((z, z.masked_fill(draws["mask"], 0), z + draws["jitter"])):
        first = observed[:, -1:] + m.predictor.ahead_block(observed)
        context = torch.cat([observed[:, 2:], first], 1)
        second = first[:, -1:] + m.predictor.ahead_block(context)
        torch.testing.assert_close(torch.cat(seen[2*c::6]), observed)
        torch.testing.assert_close(torch.cat(seen[2*c+1::6]), context)
        full = (m.paint(torch.cat([first, second], 1)) * 255).round().byte()
        if c == 0:
            assert torch.equal(full, m.dream(x, 16))
        np.testing.assert_array_equal(selected[c], full[:, [7, 15]].numpy())
        expected, found, kinds = W.read_things(exam, e, s, full.numpy())
        sq = W.sq(full.numpy(), W.real(exam, e, s, 16)[0])
        d, f, errors, labels = P.readings(exam, selected[c])
        np.testing.assert_array_equal(d, expected[..., [7, 15]])
        np.testing.assert_array_equal(f, found[..., [7, 15]])
        np.testing.assert_array_equal(errors, sq[:, [7, 15]])
        assert kinds == labels


def test_changes_subtract_the_same_seed_and_pool_squared_errors_before_roots():
    shape = (3, 2, 4, 3)
    dist = np.zeros((*shape, 4, 2, 2))
    found = np.ones_like(dist, bool)
    kinds = ["food", "poison", "food", "poison"]
    sq = np.zeros((*shape, 2, 2))
    # Eight loses one of two food discs at +8 on every start and exam for seed 1.
    found[0, 0, :, 1, 0, :, 0] = False
    dist[1, 0, :, 1, 2, 1, 0] = 3
    found[..., 1, :, :] = False  # poison never counts toward the food measure
    sq[2, 1, 0, 2, :, 1] = 4**2 * 4096
    sq[2, 1, :, 0, :, 1] = 4096
    scores = P.summarize(dict(dist=dist, found=found, kinds=kinds, sq=sq))
    assert scores["food_change"][0, 0, 1, 0] == -.5
    assert scores["food_change"][1, 0, 1, 0] == -.25
    assert scores["food_vs_eight"][1, 0, 1, 0] == .25
    assert scores["food_vs_eight"][1, 1, 1, 0] == 0
    assert scores["rmse"][2, 1, 2, 1] == 2
    assert scores["rmse_change"][2, 1, 2, 1] == 1
    assert scores["rmse_change"][2, 0, 2, 1] == 0
    assert "| Mask | 1 | mask | 8 | 75.00% | -25.00 | +25.00 |" in P.report(scores)


def test_load_matching_60k_runs_only(tmp_path):
    baseline = tmp_path / "baseline"
    for j in (1, 2):
        for name in ("Eight", "Mask", "Jitter"):
            root = baseline if name == "Eight" else tmp_path
            run = root / f"{name}_s{j}"
            run.mkdir(parents=True)
            m = L.Model(SMALL) if name == "Eight" else R.Model(dict(SMALL, perturb=name.lower()))
            cfg = dict(seed=j, config=dict(env={"renew": 500}, model=m.cfg, online=dict(steps=60000)))
            (run / "info.json").write_text(json.dumps(cfg))
            L.save(m, run / "ckpt_00060000.pt")
    runs, env = P.models(tmp_path, baseline)
    assert len(runs) == 6 and env == {"renew": 500}
    assert runs["Jitter", 1].cfg["perturb"] == "jitter"
    assert not any(m.training for m in runs.values())
    (tmp_path / "Mask_s2/info.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="configuration"):
        P.models(tmp_path, baseline)


def test_probe_command_reuses_each_draw_for_all_six_runs(tmp_path, monkeypatch):
    models = {(name, seed): (name, seed) for name in P.ARMS for seed in P.SEEDS}
    e, s = np.repeat(np.arange(16), 16), np.tile(np.arange(16), 16)
    draws_by_exam = {}
    visits = []

    def fake_exam(env, name):
        return SimpleNamespace(seed=P.EXAMS[name], regular=lambda: (e, s), frames=np.zeros(1, np.uint8))

    def fake_forecasts(model, exam, draws):
        visits.append((model, exam.seed))
        assert draws_by_exam.setdefault(exam.seed, draws) is draws
        return range(3)

    def fake_readings(exam, condition):
        return (np.zeros((4, 256, 2)), np.ones((4, 256, 2), bool),
                np.full((256, 2), condition**2 * 4096), ["food", "poison", "food", "poison"])

    monkeypatch.setattr(P, "models", lambda out, ref: (models, {}))
    monkeypatch.setattr(P, "exam_for", fake_exam)
    monkeypatch.setattr(P, "forecasts", fake_forecasts)
    monkeypatch.setattr(P, "readings", fake_readings)
    monkeypatch.setattr(sys, "argv", ["regular_probe.py", "--out", str(tmp_path), "--baseline", "baseline"])
    P.main()
    assert len(set(visits)) == len(visits) == 24
    with np.load(tmp_path / "probe.npz") as records:
        assert records["exams"].tolist() == [1001, 3001, 3002, 3003]
        assert records["step"] == 60000 and records["ticks"].tolist() == [8, 16]
        assert records["dist"].shape == (3, 2, 4, 3, 4, 256, 2)
        assert records["sq"].shape == (3, 2, 4, 3, 256, 2)
        assert len(np.unique(records["draw_sha256"])) == 8
        np.testing.assert_array_equal(records["rmse"][0, 1, :, 1], [0, 1, 2])
        assert P.report(P.summarize(records)) == (tmp_path / "probe.md").read_text()

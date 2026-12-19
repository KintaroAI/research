"""Task 00211. Verify paired decisions, Ordinary archives and hidden-state-free forecasts."""
from itertools import product
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
import fixed_mask_eval as M


MARKS = {d: {name: f"{d}-{name}" for name in M.E.EXAMS} for d in M.E.DOMAINS}


def synthetic():
    data = dict(ticks=M.TICKS, cycles=M.CYCLES)
    for arm, last, d in product(("Ordinary", "Split", "Alternating"), M.E.DOMAINS, M.E.DOMAINS):
        prefix = f"{arm}_Live_{last}_{d}_"
        data[prefix+"n"] = np.full((4, 2, 3, 3), 200)
        for key in (("ball",) if d == "court" else ("food", "centre")):
            data[prefix+key] = np.full((4, 2, 3, 3), .25)
    return data


def test_same_retained_skill_required_across_controls():
    data = synthetic()
    # Split beats Ordinary on ball and Alternating on food, with no shared lead.
    data["Ordinary_Live_discs_court_ball"][..., 1] = .22
    data["Alternating_Live_court_discs_food"][..., 1] = .22
    data["Split_Live_court_discs_centre"][..., 1] = .75
    data["Split_Live_discs_court_ball"][..., 0] = .75
    data["Split_Live_court_court_ball"][..., 1] = .75
    result = M.decisions(data, "Split")
    assert result["primary"] == dict(ball=False, food=False, no_deficit=True, retention=False, both=False)
    data["Alternating_Live_discs_court_ball"][..., 1] = .22
    one = M.decisions(data, "Split")["primary"]
    assert one["retention"] and one["ball"] and not one["food"] and not one["both"]
    data["Ordinary_Live_court_discs_food"][..., 1] = .22
    both = M.decisions(data, "Split")["primary"]
    assert both["retention"] and both["both"]
    # A deficit against either control in a recent skill disqualifies both leads.
    data["Alternating_Live_discs_discs_food"][..., 1] = .28
    veto = M.decisions(data, "Split")["primary"]
    assert veto["ball"] and veto["food"] and not veto["no_deficit"]
    assert not veto["retention"] and not veto["both"]


def test_paired_recording_threshold_and_omissions():
    data = synthetic()
    scores = data["Alternating_Live_discs_court_ball"]
    scores[:3, 0, 0, 1] = scores[1:, 1, 0, 1] = .34
    assert not M.decisions(data, "Alternating")["primary"]["retention"]
    scores[0, 1, 0, 1] = .34
    result = M.decisions(data, "Alternating")
    assert result["controls"] == ["Ordinary"] and len(result["comparisons"]) == 18
    assert result["primary"]["retention"] and not result["endpoint"]["retention"]
    assert [r["retention"] for r in result["omissions"]] == [False, True, True]
    data["Ordinary_Live_discs_court_n"][0, 0, 1, 1] -= 1
    with pytest.raises(AssertionError):
        M.decisions(data, "Alternating")


@pytest.mark.parametrize("arm,extra", [("Split", []), ("Routed", []), ("Alternating", ["--other", "wrong"])])
def test_required_control_and_bad_follow_status(tmp_path, arm, extra):
    with pytest.raises(SystemExit):
        M.main(["--out", str(tmp_path), "--arm", arm, "--summary", "--ordinary", "control", *extra])
    (tmp_path / f"{arm}_s1.status").write_text("1")
    with pytest.raises(RuntimeError, match="missing .*ckpt_00158000.pt"):
        M.evaluate(tmp_path, arm, 1, MARKS, follow=True)
    with pytest.raises(ValueError):
        M.evaluate(tmp_path, "Ordinary", 1, MARKS)


def test_read_archived_short_and_score_each_new_arm_once(tmp_path, monkeypatch, capsys):
    """Exercise both CLI modes and the actual paired record reader on miniature measurements."""
    roots = {arm: tmp_path / arm for arm in ("Ordinary", "Split", "Alternating")}
    config = dict(model=M.MODEL, env=M.env("discs"), court=M.env("court"),
                  online=dict(steps=240000, batch=8, watch=1))
    scored = []

    def latent(path, step, device):
        assert path.name == "Live" and device == "cpu"
        return SimpleNamespace(step=step, model=SimpleNamespace(cfg=M.MODEL), close=lambda: None)

    def exam_for(env, name):
        d = "court" if env["kind"] == "breakout" else "discs"
        return SimpleNamespace(domain=d, name=name, regular=lambda: (np.zeros(256),))

    def score(model, exam):
        scored.append(model.step)
        d = exam.domain
        kinds = np.repeat(M.E.KINDS[d], 2 if d == "discs" else 1)
        dist = np.full((len(kinds), 256, 3), 2.)
        found = np.arange(256)[None, :, None] < (model.step // 1000)
        raw = dict(kinds=kinds, dist=dist, found=np.broadcast_to(found, dist.shape), ticks=M.TICKS,
                   sq=np.zeros((256, 3)), e=np.repeat(np.arange(16), 16), s=np.tile(M.E.W.STARTS, 16))
        if d == "discs":
            raw.update(cdist=dist, cfound=raw["found"], area=np.ones_like(dist))
        return raw

    monkeypatch.setattr(M.E.L, "Latent", latent)
    monkeypatch.setattr(M.E, "exam_for", exam_for)
    monkeypatch.setattr(M.E, "fingerprint", lambda x: MARKS[x.domain][x.name])
    monkeypatch.setattr(M.C, "score", score)
    monkeypatch.setattr(M, "marks", lambda _: MARKS)
    for arm, seed in product(roots, (1, 2)):
        name = "Short" if arm == "Ordinary" else arm
        run = roots[arm] / f"{name}_s{seed}"
        run.mkdir(parents=True)
        info = dict(arm=name, seed=seed, first=M.FIRST[seed], kind="latent", block=2000,
                    views=M.C.views("Short") if name == "Short" else ["Live"], config=config)
        (run / "info.json").write_text(json.dumps(info))
        if arm == "Ordinary":
            M.C.evaluate(roots[arm], name, seed, "Live", MARKS)
        else:
            M.main(["--out", str(roots[arm]), "--arm", arm, "--seed", str(seed)])
    M.evaluate(roots["Split"], "Split", 2, MARKS)
    assert len(scored) == 288
    for arm in ("Alternating", "Split"):
        args = ["--out", str(roots[arm]), "--arm", arm, "--summary", "--ordinary", str(roots["Ordinary"])]
        if arm == "Split":
            args.extend(["--other", str(roots["Alternating"])])
        M.main(args)
        result = json.loads((roots[arm] / "decisions.json").read_text())
        assert len(result["comparisons"]) == (36 if arm == "Split" else 18)
        assert not result["primary"]["retention"]
        with np.load(roots[arm] / "worlds.npz") as f:
            assert ("Split_Live_discs_court_ball" in f) == (arm == "Split")
            scores = f["Ordinary_Live_court_discs_food"]
            np.testing.assert_array_equal(scores[0, :, 0, 1], [158/256, 160/256])
            np.testing.assert_array_equal(scores, f[f"{arm}_Live_court_discs_food"])
            np.testing.assert_array_equal(1-scores, f[f"{arm}_Live_court_discs_lost"])
    assert "Ordinary | court | 1 | 0.6172" in capsys.readouterr().out
    path = roots["Alternating"] / "exams/court/work/Alternating_s1_Live_158000.npz"
    path.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="damaged"):
        M.collect(roots, MARKS)
    M.evaluate(roots["Alternating"], "Alternating", 1, MARKS)
    assert len(scored) == 289 and scored[-1] == 158000


def test_routed_adapter_checks_exact_partition_and_selected_world(tmp_path):
    import torch
    import fixed_mask as F

    run = tmp_path / "Routed_s1"
    for d in M.E.DOMAINS:
        (run / d).mkdir(parents=True)
    cfg = dict(model=M.MODEL, env=M.env("discs"), court=M.env("court"), online=dict(steps=240000, batch=8, watch=1))
    info = dict(arm="Routed", seed=1, first="court", kind="latent", block=2000,
                views=["court", "discs"], config=cfg, mask_sha256=M.MASK_HASH)
    (run / "info.json").write_text(json.dumps(info))
    F.prepare(tmp_path)
    model = M.E.L.Model(M.MODEL)
    mask, digest = F.load_mask(tmp_path, model)
    both = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
    tr = F.RoutedTrainer(model, mask, graph=False)
    tr.write(run, 158000, digest)
    with pytest.raises(ValueError, match="evaluated world"):
        M.adapter(tmp_path, "Routed", 1, 158000)
    for domain in M.E.DOMAINS:
        reader = M.adapter(tmp_path, "Routed", 1, 158000, domain=domain)
        actual = torch.nn.utils.parameters_to_vector(reader.model.parameters()).detach()
        expected = both * torch.from_numpy(mask if domain == "court" else ~mask)
        assert torch.equal(actual, expected)
        reader.close()
    path = run / "court" / "ckpt_00158000.pt"
    saved = torch.load(path, weights_only=True, map_location="cpu")
    for change in ({"domain": "discs"}, {"mask_sha256": "wrong"}):
        torch.save({**saved, **change}, path)
        with pytest.raises(ValueError, match="route or partition"):
            M.adapter(tmp_path, "Routed", 1, 158000, "court")
    next(iter(saved["state"].values())).fill_(1.)
    torch.save(saved, path)
    with pytest.raises(ValueError, match="inactive weights"):
        M.adapter(tmp_path, "Routed", 1, 158000, "court")
    bits = tmp_path / "mask.bin"
    bits.write_bytes(bytes(bits.stat().st_size))
    with pytest.raises(ValueError, match="Partition"):
        M.adapter(tmp_path, "Routed", 1, 158000, "discs")


def test_routed_scorer_selects_world_independently_of_last_visit(tmp_path, monkeypatch):
    loaded, waited, markers = [], [], []

    def adapter(out, arm, seed, step, domain):
        loaded.append((step, domain))
        return SimpleNamespace(domain=domain, close=lambda: None)

    def fake_exam(env, name):
        d = "court" if env["kind"] == "breakout" else "discs"
        return SimpleNamespace(domain=d, name=name, regular=lambda: (np.zeros(256),))

    def score(model, exam):
        assert model.domain == exam.domain

    monkeypatch.setattr(M, "adapter", adapter)
    monkeypatch.setattr(M, "wait_for_checkpoint", lambda run, view, step: waited.append((step, view)))
    monkeypatch.setattr(M.E, "exam_for", fake_exam)
    monkeypatch.setattr(M.E, "fingerprint", lambda x: MARKS[x.domain][x.name])
    monkeypatch.setattr(M.C, "score", score)
    monkeypatch.setattr(M.C, "measure", lambda raw, d: dict.fromkeys(M.E.KINDS[d]))
    monkeypatch.setattr(M.E, "save", lambda path, raw, meta: markers.append((path, meta)))
    M.evaluate(tmp_path, "Routed", 2, MARKS, follow=True)
    assert waited == loaded == list(product((158000, 160000, 198000, 200000, 238000, 240000), M.E.DOMAINS))
    assert len(markers) == 48
    for path, meta in markers:
        assert path.name == f"Routed_s2_Live_{meta['step']}"
        assert meta["route"] == meta["domain"] == path.parent.parent.name
        assert meta["mask_sha256"] == M.MASK_HASH

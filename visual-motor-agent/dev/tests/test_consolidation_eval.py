"""Task 00204. Check scoring and decisions without loading models or real exams."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
import consolidation_eval as C


MARKS = {d: {name: f"{d}-{name}" for name in C.E.EXAMS} for d in C.E.DOMAINS}


def test_sources_exposures_and_labels(tmp_path):
    assert C.source(tmp_path, "Court", "Before", 1) == tmp_path / "Court_Ordinary_s1"
    assert C.source(tmp_path, "Discs", "Slow", 2) == tmp_path / "Discs_Constant_s2/slow"
    paths = set()
    for first in C.ORDERS:
        for arm in C.ARMS:
            for seed in (1, 2):
                for d in C.E.DOMAINS:
                    for step in C.steps(arm):
                        for path, meta in C.records(tmp_path, first, d, arm, seed, step, MARKS):
                            paths.add(path)
                            assert path.name == f"{first}_{arm}_s{seed}_{step}"
                            assert meta["frames"] == MARKS[d][path.parent.name]
                            assert meta["seed"] in (1001, 3001, 3002, 3003)
                            assert meta["global_step"] == 120000 + step
                            assert meta["exposure"] == (120000 if d == first.lower() else step)
    assert len(paths) == 672
    for arm, step in (("Before", 2000), ("Slow", 0), ("Ordinary", 120000)):
        with pytest.raises(ValueError):
            next(C.records(tmp_path, "Discs", "court", arm, 1, step, MARKS))


def test_before_cpu_scoring_resume_and_hash(tmp_path, monkeypatch):
    run = tmp_path / "Court_Ordinary_s1"
    run.mkdir()
    cfg = dict(C.E.L.DEFAULT, clip=4, joint=1, block=8, tokens=16, wide=1)
    info = dict(first="Court", new="discs", seed=1, arm="Ordinary", new_steps=20000,
                config=dict(model=cfg, online=dict(steps=120000, batch=8, watch=1),
                            env=C.env("discs"), court=C.env("court")))
    (run / "info.json").write_text(json.dumps(info))
    opened, closed, scored, waited = [], [], [], []

    def latent(path, step, device):
        opened.append((path, step, device))
        return SimpleNamespace(model=SimpleNamespace(cfg=cfg), close=lambda: closed.append(step))

    def exam_for(env, name):
        d = "court" if env["kind"] == "breakout" else "discs"
        return SimpleNamespace(d=d, name=name, regular=lambda: (np.zeros(256),))

    def score(adapter, exam):
        scored.append((exam.d, exam.name))
        kinds = np.array(C.E.KINDS[exam.d])
        dist = np.full((2, 256, 5), 2.)
        if exam.d == "court":
            dist[0, 200:] = np.nan
        found = np.isfinite(dist)
        found[0, :10] = False
        raw = dict(dist=dist, found=found, kinds=kinds, sq=np.zeros((256, 5)))
        if exam.d == "discs":
            raw.update(cdist=dist, cfound=found)
        return raw

    monkeypatch.setattr(C.E, "exam_for", exam_for)
    monkeypatch.setattr(C.E, "fingerprint", lambda e: MARKS[e.d][e.name])
    monkeypatch.setattr(C.E, "score", score)
    monkeypatch.setattr(C.E.L, "Latent", latent)
    monkeypatch.setattr(C.E, "wait_for_step", lambda *args: waited.append(args))
    args = (tmp_path, "Court", "Before", 1, MARKS)
    C.evaluate(*args, follow=True)
    C.evaluate(*args, follow=True)
    assert opened == [(run, 0, "cpu")] and closed == [0]
    assert waited == [(run, 1, 20000)]
    assert len(scored) == len(set(scored)) == 8
    path, meta = next(C.records(tmp_path, "Court", "court", "Before", 1, 0, MARKS))
    assert json.loads(path.with_suffix(".json").read_text())["held"]["ball"] == [.95] * 5
    path.with_suffix(".npz").write_bytes(b"partial")
    assert not C.E.complete(path, meta)
    C.evaluate(*args)
    assert len(scored) == 9 and scored[-1] == ("court", meta["exam"])
    assert C.E.complete(path, meta)


def test_per_recording_weights_exact_boundary_and_paired_omissions():
    n = np.repeat([[200], [100], [200], [100]], 2, axis=1)
    before = np.full((4, 2, 1), .5)
    after = np.full((4, 2, 5), .5)
    after[:3, :, 0] = .35
    row = C.compare(after, before, n)
    assert row["verdict"] == "behind" and row["endpoint"] == "unresolved"
    assert row["omissions"] == ["unresolved"] + ["behind"] * 4
    np.testing.assert_allclose(row["mean"], [-.0225, -.0225])
    after[:3, 0, -1] = after[1:, 1, -1] = .53
    assert C.compare(after, before, n)["endpoint"] == "unresolved"
    after[0, 1, -1] = .53
    assert C.compare(after, before, n)["endpoint"] == "ahead"


def scores():
    data = dict(ticks=C.E.TICKS, steps=C.STEPS, switch=C.SWITCH)
    for first in C.ORDERS:
        for d in C.E.DOMAINS:
            for arm in C.ARMS:
                shape = (4, 2, len(C.steps(arm)), 5)
                prefix = f"{first}_{d}_{arm}_"
                data[prefix + "n"] = np.full(shape, 200)
                for field in (*C.E.KINDS[d], "lost", "second_lost", "rmse", "centre"):
                    data[prefix + field] = np.full(shape, .25)
    return data


def test_only_combined_at_endpoint_can_extend(tmp_path, monkeypatch, capsys):
    data = scores()
    # Large gains outside the primary reader, method, horizon or endpoint.
    data["Court_court_Slow_ball"][:] = .80
    data["Court_discs_Slow_food"][:] = .80
    data["Court_court_Decay_ball"][:] = .60
    data["Court_court_Decay_ball"][:, :, -1, 1] = .25
    data["Court_discs_Decay_food"][:] = .60
    data["Discs_discs_Decay_centre"][:] = .80
    data["Discs_court_Decay_ball"][:] = .80
    # Constant qualifies in Court first only. The endpoint is a lead on old,
    # unresolved vs Ordinary on new and a lead vs Before on new.
    data["Court_court_Constant_ball"][:, :, -1, 1] = .28
    data["Court_discs_Constant_food"][:, :, -1, 1] = .28
    data["Court_discs_Ordinary_food"][:, :, -1, 1] = .30
    monkeypatch.setattr(C, "marks", lambda _: MARKS)
    monkeypatch.setattr(C, "collect", lambda *_: data)
    C.main(["--out", str(tmp_path), "--summary"])
    assert "20k rule" in capsys.readouterr().out
    report = json.loads((tmp_path / "decisions.json").read_text())
    assert len(report["comparisons"]) == 126
    assert report["extension"] == dict(Court=dict(Decay=False, Constant=True),
                                        Discs=dict(Decay=False, Constant=False), extend=["Constant"])
    with np.load(tmp_path / "worlds.npz") as f:
        assert f["Court_court_Before_ball"].shape == (4, 2, 1, 5)
    data["Court_discs_Ordinary_food"][:, :, -1, 1] = .31
    assert not C.decisions(data)["extension"]["extend"]  # New task deficit.
    data["Court_discs_Ordinary_food"][:, :, -1, 1] = .25
    data["Court_discs_Before_food"][:] = .28
    assert not C.decisions(data)["extension"]["extend"]  # No gain over the switch.
    data["Court_court_Slow_n"][0, 1, 2, 0] = 199
    with pytest.raises(AssertionError):
        C.decisions(data)

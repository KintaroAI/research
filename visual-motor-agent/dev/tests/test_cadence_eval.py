"""Task 00207. Check both phase orders, project readers, archive handling and decisions."""
from itertools import product
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import cadence_eval as C


MARKS = {d: {name: f"{d}-{name}" for name in C.E.EXAMS} for d in C.E.DOMAINS}


def test_last_world_exposure_and_step(tmp_path):
    paths = set()
    for arm, block in zip(C.ARMS, (1, 2000, 20000, 2000), strict=True):
        for seed, first in ((1, "court"), (2, "discs")):
            series = list(C.snapshots(arm, seed))
            assert [step for _, _, step in series] == [t for c in C.CYCLES for t in (c - block, c)]
            for cycle, last, step in series:
                assert (last == first) == (step < cycle)
                for d, view in product(C.E.DOMAINS, C.views(arm)):
                    for path, m in C.records(tmp_path, arm, seed, view, cycle, last, d, MARKS):
                        assert m["last"] == last and m["step"] == step
                        assert m["exposure"] == cycle//2 - (block if d != first and last == first else 0)
                        assert m["frames"] == MARKS[d][path.parent.name]
                        assert m["seed"] in (1001, 3001, 3002, 3003)
                        paths.add(path)
    assert len(paths) == 2112
    with pytest.raises(ValueError):
        next(C.records(tmp_path, "Long", 1, "Reward", 160000, "court", "discs", MARKS))


@pytest.mark.parametrize("domain", ["court", "discs"])
def test_three_offsets_match_standard_dream(tmp_path, domain):
    exam = C.E.W.Exam(C.env(domain), seed=1001, copies=2, ticks=170, starts=(63, 80, 112))
    torch.manual_seed(13)
    m = C.E.L.Model(dict(clip=4, joint=1, block=8, tokens=16, window=32, code=4, depth=4,
                         d_model=16, layers=1, heads=2))
    C.E.L.save(m, tmp_path / "ckpt_00160000.pt")
    model = C.E.L.Latent(tmp_path, 160000, device="cpu")
    a = C.score(model, exam)
    e, s = exam.regular()
    f, _ = C.E.W.dreams(model, exam, e, s, 32, warm=64)
    d, found, kinds = C.E.W.read_things(exam, e, s, f)
    ix = [7, 15, 31]
    np.testing.assert_array_equal(a["dist"], d[..., ix])
    np.testing.assert_array_equal(a["found"], found[..., ix])
    np.testing.assert_array_equal(a["sq"], C.E.W.sq(f, C.E.W.real(exam, e, s, 32)[0])[:, ix])
    row = C.measure(a, domain)
    for kind, scores in C.E.W.hold_summary(d, found, kinds).items():
        np.testing.assert_array_equal(row[kind], np.array(scores["held"])[ix])
    if domain == "discs":
        for j, thing in enumerate(exam.things(e, s + 16)):
            for key, expected in zip(("cdist", "cfound", "area"), C.E.TW.centre(f[:, 15], thing), strict=True):
                np.testing.assert_array_equal(a[key][j, :, 1], expected)
        a["cfound"][:, :, 1] = False
        assert np.isnan(C.measure(a, domain)["area"][1])
    else:
        assert "area" not in row
    model.close()


def test_boundary_common_recordings_and_omissions():
    n = np.array([[100, 100], [200, 200], [100, 100], [200, 200]])
    left, right = np.zeros((2, 4, 2, 3))
    left[:3, 0, 0] = left[1:, 1, 0] = .09
    assert C.compare(left, right, n)["verdict"] == "unresolved"
    left[0, 1, 0] = .09
    row = C.compare(left, right, n)
    assert row["verdict"] == "ahead" and row["endpoint"] == "unresolved"
    assert row["omissions"] == ["unresolved", "ahead", "ahead"]
    assert C.compare(right, left, n)["verdict"] == "behind"


def synthetic_scores():
    data = dict(cycles=C.CYCLES, ticks=C.TICKS)
    for arm in C.ARMS:
        for view, last, d in product(C.views(arm), C.E.DOMAINS, C.E.DOMAINS):
            prefix = f"{arm}_{view}_{last}_{d}_"
            shape = (4, 2, 3, 3)
            data[prefix + "n"] = np.full(shape, 200)
            for field in (*C.E.KINDS[d], "lost", "second_lost", "rmse"):
                data[prefix + field] = np.full(shape, .25)
            if d == "discs":
                data[prefix + "centre"] = np.full(shape, .25)
                data[prefix + "area"] = np.full(shape, np.nan)
    return data


def test_retention_and_reward_tests(tmp_path, monkeypatch, capsys):
    data = synthetic_scores()
    # A gain when the world was last seen is insufficient, as is an endpoint-only gain.
    data["Long_H7000_court_court_ball"][..., 1] = .35
    data["Long_H7000_discs_court_ball"][:, :, -1, 1] = .31
    data["Short_H7000_court_discs_food"][..., 1] = .28
    data["Short_Reward_discs_court_ball"][..., 1] = .35
    data["Short_Reward_court_discs_food"][..., 1] = .28
    monkeypatch.setattr(C, "marks", lambda path: MARKS)
    monkeypatch.setattr(C, "collect", lambda *args: data)
    C.main(["--out", str(tmp_path), "--summary"])
    assert "Retention at +16" in capsys.readouterr().out
    result = json.loads((tmp_path / "decisions.json").read_text())
    assert len(result["comparisons"]) == 432
    assert result["retention"]["Short"]["H7000"]
    assert not result["retention"]["Long"]["H7000"]
    assert result["reward"]
    assert result["scores"]["Short_H7000_court_discs_area"]["mean"][0][0] is None
    np.testing.assert_allclose(result["scores"]["Long_H7000_discs_court_ball"]["mean"][1][1], .27)
    data["Short_H7000_court_court_ball"][..., 1] = .22
    data["Short_Control_discs_court_ball"][..., 1] = .34
    assert not C.decisions(data)["retention"]["Short"]["H7000"]
    assert not C.decisions(data)["reward"]
    data["Short_Control_discs_court_ball"][..., 1] = .25
    data["Short_Reward_court_court_ball"][..., 1] = .21
    assert not C.decisions(data)["reward"]
    data["Long_H7000_court_court_n"][0, 0, 1, 1] -= 1
    with pytest.raises(AssertionError):
        C.decisions(data)


def test_score_resume_hash_and_collect(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(C, "ARMS", ("Long",))
    monkeypatch.setattr(C, "views", lambda arm: ("Live",))
    cfg = dict(C.E.L.DEFAULT, clip=4, joint=1, wide=1, window=32, block=8, tokens=16, size=64)
    config = dict(model=cfg, env=C.env("discs"), court=C.env("court"), online=dict(steps=240000, batch=8, watch=1))
    for seed in (1, 2):
        run = tmp_path / f"Long_s{seed}"
        (run / "Live").mkdir(parents=True)
        info = dict(arm="Long", seed=seed, first=C.FIRST[seed], kind="latent", block=20000, views=["Live"], config=config)
        (run / "info.json").write_text(json.dumps(info))
    scored = []

    def latent(path, step, device):
        assert path.name == "Live" and device == "cpu"
        return SimpleNamespace(step=step, model=SimpleNamespace(cfg=cfg), close=lambda: None)

    def exam_for(env, name):
        d = "court" if env["kind"] == "breakout" else "discs"
        return SimpleNamespace(domain=d, name=name, regular=lambda: (np.zeros(256),))

    def score(model, exam):
        scored.append(model.step)
        d = exam.domain
        kinds = np.repeat(C.E.KINDS[d], 2 if d == "discs" else 1)
        dist = np.full((len(kinds), 256, 3), 3.)
        dist[:, :model.step//10000, :] = 2.
        if d == "court":
            dist[0, 200:] = np.nan
        raw = dict(kinds=kinds, dist=dist, found=np.isfinite(dist), ticks=C.TICKS, sq=np.zeros((256, 3)),
                   e=np.repeat(np.arange(16), 16), s=np.tile(C.E.W.STARTS, 16))
        if d == "discs":
            raw.update(cdist=dist, cfound=raw["found"], area=np.ones_like(dist))
        return raw

    monkeypatch.setattr(C.E.L, "Latent", latent)
    monkeypatch.setattr(C.E, "exam_for", exam_for)
    monkeypatch.setattr(C.E, "fingerprint", lambda x: MARKS[x.domain][x.name])
    monkeypatch.setattr(C, "score", score)
    for seed in (1, 2, 1):
        C.evaluate(tmp_path, "Long", seed, "Live", MARKS)
    assert len(scored) == 96
    table = C.collect(tmp_path, MARKS)
    np.testing.assert_array_equal(table["Long_Live_court_court_ball"][0, :, 0, 1], [14/200, 16/200])
    path = tmp_path / "exams/court/work/Long_s1_Live_140000.npz"
    path.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="damaged"):
        C.collect(tmp_path, MARKS)
    C.evaluate(tmp_path, "Long", 1, "Live", MARKS)
    assert len(scored) == 97 and scored[-1] == 140000

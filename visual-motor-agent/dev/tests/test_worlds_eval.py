"""CPU checks for the two-domain schedule, intermittent ball and fixed pre-switch reference."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import clip_eval
import latent_wm as L
import wm_measures as W
import worlds_eval as E


def test_sources_keep_physical_and_global_checkpoints_distinct(tmp_path):
    archive = tmp_path / "archive"
    for domain, reference in (("court", tmp_path / "Sequence_s2"), ("discs", archive / "Four_s2")):
        for tick in E.STEPS:
            assert E.source(tmp_path, archive, domain, "Separate", 2, tick) == (reference, tick // 2)
            for arm in ("Mixed", "Sequence"):
                assert E.source(tmp_path, archive, domain, arm, 2, tick) == (tmp_path / f"{arm}_s2", tick)
            _, meta = next(E.records(tmp_path, archive, domain, "Sequence", 2, tick))
            assert meta["exposure"] == (120000 if domain == "court" else tick - 120000)
    path, meta = next(E.records(tmp_path, archive, "court", "Separate", 2, 240000))
    assert path == tmp_path / "exams/court/work/Separate_s2_120000"
    assert meta["run"] == "Sequence_s2" and meta["step"] == 120000 and meta["global_step"] == 240000


@pytest.mark.parametrize("domain,config", [("discs", "W1_discs"), ("court", "W1_breakout")])
def test_scores_match_full_dream_and_reader(tmp_path, domain, config):
    path = Path(__file__).resolve().parents[1] / f"configs/{config}.json"
    env = json.loads(path.read_text())["env"]
    exam = W.Exam(env, seed=1001, copies=2, ticks=330, starts=(63, 100, 165, 229))
    e, s = exam.regular()
    torch.manual_seed(1)
    m = L.Model(dict(clip=4, block=8, window=32, tokens=16, joint=1, code=4, depth=4, d_model=16, layers=1, heads=2))
    L.save(m, tmp_path / "ckpt_00120000.pt")
    adapter = L.Latent(tmp_path, 120000, device="cpu")
    a = E.score(adapter, exam)
    fd, _ = W.dreams(adapter, exam, e, s, 100)
    adapter.close()
    idx = np.asarray(E.TICKS) - 1
    dist, found, kinds = W.read_things(exam, e, s, fd)
    np.testing.assert_array_equal(a["dist"], dist[..., idx])
    np.testing.assert_array_equal(a["found"], found[..., idx])
    np.testing.assert_array_equal(a["sq"], W.sq(fd, W.real(exam, e, s, 100)[0])[:, idx])
    if domain == "discs":
        centre, seen, _ = clip_eval.centres(exam, e, s, fd, E.TICKS)
        np.testing.assert_allclose(a["cdist"], centre, rtol=1e-6)
        np.testing.assert_array_equal(a["cfound"], seen)
    else:
        assert "cdist" not in a and np.isnan(a["dist"][0]).any()
    values = E.measure(a, domain)
    for key, reading in W.hold_summary(dist, found, kinds).items():
        np.testing.assert_array_equal(values[key], np.asarray(reading["held"])[idx])


def test_inactive_ball_is_neither_held_nor_lost():
    kinds = np.array(["ball", "paddle"])
    d = np.array([[2., 3., np.nan, 0.], [3., 0., 0., 2.]])[..., None]
    f = np.array([[True, True, False, False], [True, False, True, True]])[..., None]
    a = dict(kinds=kinds, dist=d, found=f, sq=np.full((4, 1), 4096))
    values = E.measure(a, "court")
    assert values["n"].item() == 3
    assert values["ball"] == values["lost"] == [1 / 3]
    assert values["paddle"] == [.5] and values["second_lost"] == [.25]
    f[0, 2] = True
    with pytest.raises(ValueError):
        E.measure(a, "court")


def test_before_switch_comparison_uses_only_last_court_only_save():
    data = {f"{domain}_{arm}_{key}": np.zeros((4, 2, 6, 5)) for arm in E.ARMS
            for domain, keys in (("discs", ("food", "centre")), ("court", ("ball",))) for key in keys}
    data["court_Separate_ball"][:, :, :5] = 1
    data["court_Sequence_ball"][:3, :, 2, 0] = .19
    data["discs_Mixed_centre"][:, :, :, 1] = .04
    decisions = E.decisions(data)
    assert len(decisions) == 14
    before = decisions["court Sequence minus Pre ball +8"]
    assert before["verdict"] == "ahead"
    assert before["omissions"] == ["ahead"] * 2 + ["unresolved"] + ["ahead"] * 3
    assert decisions["court Mixed minus Separate ball +8"]["verdict"] == "behind"
    assert decisions["discs Mixed minus Sequence centre +16"]["verdict"] == "ahead"


def test_no_duplicate_before_switch_inference_or_completed_records(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    for run, schedule in ((tmp_path / "Mixed_s1", "mixed"), (tmp_path / "Sequence_s1", "sequence"),
                          (archive / "Four_s1", None)):
        run.mkdir(parents=True)
        info = dict(seed=1, config=dict(model={}))
        if schedule:
            info["schedule"] = schedule
        (run / "info.json").write_text(json.dumps(info))
    monkeypatch.setattr(E, "EXAMS", {"work": 1001})
    monkeypatch.setattr(E, "make_exam", lambda cfg, domain, name:
                        SimpleNamespace(domain=domain, regular=lambda: (np.arange(256), None)))
    monkeypatch.setattr(E, "fingerprint", lambda exam: exam.domain)
    monkeypatch.setattr(E.L, "Latent", lambda run, step, device:
                        SimpleNamespace(run=run, step=step, model=SimpleNamespace(cfg={}), close=lambda: None))
    visits = []

    def score(model, exam):
        visits.append((model.run.name, model.step, exam.domain))
        return dict(dist=np.zeros((2, 1, 5)), found=np.ones((2, 1, 5), bool), kinds=E.KINDS[exam.domain])

    monkeypatch.setattr(E, "score", score)
    for _ in range(2):
        E.evaluate(tmp_path, archive, [1], {"discs": {"work": "discs"}, "court": {}}, False)
    assert len(visits) == len(set(visits)) == 36
    assert visits.count(("Sequence_s1", 120000, "court")) == 1

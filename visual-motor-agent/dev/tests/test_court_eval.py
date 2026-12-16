"""Read small CPU forecasts, including times with no visible ball."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import court_eval as E
import latent_wm as L
import wm_measures as W


@pytest.fixture(scope="module")
def exam():
    return W.Exam(E.ENV, seed=1001, copies=2, ticks=330, starts=(63, 100, 165, 229))


@pytest.mark.parametrize("block", [4, 8, 16])
def test_full_dream_and_repaint(tmp_path, exam, block):
    torch.manual_seed(5)
    model = L.Model(dict(clip=4, block=block, window=24+block, joint=1, tokens=16,
                         code=4, depth=4, d_model=16, layers=1, heads=2))
    L.save(model, tmp_path / "ckpt_00005000.pt")
    adapter = E.load_adapter(tmp_path, 5000, device="cpu")
    e, s = exam.regular()
    a, meta = E.score(adapter, exam, workers=2)
    fd, _ = W.dreams(adapter, exam, e, s, 100)
    adapter.close()
    idx = np.asarray(E.TICKS) - 1
    dist, found, kinds = W.read_things(exam, e, s, fd)
    assert tuple(kinds) == E.KINDS and np.isnan(dist[0, :, idx]).any()
    np.testing.assert_array_equal(a["dist"], dist[..., idx])
    np.testing.assert_array_equal(a["found"], found[..., idx])
    np.testing.assert_array_equal(a["available"], np.isfinite(dist[..., idx]))
    np.testing.assert_array_equal(a["truth"][..., 0, :], exam.positions(e, s + 8)[0])
    np.testing.assert_array_equal(a["sq"], W.sq(fd, W.real(exam, e, s, 100)[0])[:, idx])
    np.testing.assert_array_equal(a["rmse"], np.sqrt(a["sq"] / 4096))
    assert meta["activity"] == E.variation(fd[:, :8])
    for kind, values in W.hold_summary(dist, found, kinds).items():
        np.testing.assert_array_equal(meta["held"][kind], np.array(values["held"])[idx])

    x = torch.from_numpy(exam.frames[e[:, None], s[:, None] + np.arange(-3, 1)])
    with torch.inference_mode():
        last = (255 * model.paint(model.codes(x))[:, -1:]).round().byte().numpy()
    zero = np.broadcast_to(last, fd.shape)
    d, f, _ = W.read_things(exam, e, s, zero)
    np.testing.assert_array_equal(a["zero_dist"], d[..., idx])
    np.testing.assert_array_equal(a["zero_found"], f[..., idx])
    np.testing.assert_array_equal(a["zero_sq"], W.sq(zero, W.real(exam, e, s, 100)[0])[:, idx])


def test_line_needs_three_whole_balls():
    x = W.Exam(E.ENV, seed=1001, copies=1, ticks=200, starts=(63, 85))
    # Both balls live but clipped, first in an observation and second at +8.
    x.state["live"][:] = True
    x.state["ball"][:] = (30, 30)
    x.state["ball"][0, [62, 93], 1] = 63
    a = E.prepare(x)
    assert a["available"][0, 0].all() and not a["available"][0, 1, 0]
    assert np.isnan(a["line_dist"][0, 0]).all()
    assert np.isnan(a["line_dist"][0, 1, 0]) and (a["line_dist"][0, 1, 1:] == 0).all()
    assert np.isfinite(a["line_dist"][1]).all()


def test_open_exams_and_reference_check(tmp_path, monkeypatch):
    assert set(E.EXAMS.values()) == {1001, 3001, 3002, 3003}
    with pytest.raises(ValueError, match="open court"):
        E.prepare(SimpleNamespace(seed=W.FINAL_SEED))
    with pytest.raises(ValueError, match="future frames"):
        E.prepare(SimpleNamespace(seed=1001, kind="breakout", regular=lambda: (None, np.array([63])), T=163))
    monkeypatch.setattr(E, "exam_for", lambda env, name: E.MARKS[name])
    monkeypatch.setattr(E, "fingerprint", lambda exam: exam)
    marker = tmp_path / "exams/court/work/Separate_s1_70000.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps(dict(frames=E.MARKS["work"])))
    exams = {}
    assert E.reference_marks(tmp_path, exams) == E.MARKS
    assert set(exams) == set(E.EXAMS) - {"work"}
    marker.write_text(json.dumps(dict(frames="changed")))
    with pytest.raises(ValueError, match="Unexpected court"):
        E.reference_marks(tmp_path)


def test_early_exit_resume_and_switch_guard(tmp_path, monkeypatch):
    run = tmp_path / "Quad_s2"
    run.mkdir()
    cfg = dict(env=E.ENV, model=dict(refine_steps=4), online=dict(steps=60000))
    info = dict(seed=2, config=cfg)
    (run / "info.json").write_text(json.dumps(info))
    calls = []
    monkeypatch.setattr(E, "EXAMS", {"work": 1001})
    monkeypatch.setattr(E, "reference_marks", lambda *_: E.MARKS)
    monkeypatch.setattr(E, "exam_for", lambda env, name: E.MARKS[name])
    monkeypatch.setattr(E, "fingerprint", lambda exam: exam)
    monkeypatch.setattr(E, "prepare", lambda exam: dict(e=np.arange(256)))
    monkeypatch.setattr(E, "score", lambda *args: (dict(ticks=E.TICKS), {}))

    def adapter(*args):
        calls.append(args)
        return SimpleNamespace(model=SimpleNamespace(cfg=cfg["model"]), close=lambda: None)

    monkeypatch.setattr(E, "load_adapter", adapter)
    for _ in range(2):
        E.evaluate(tmp_path, run.name, [5000], "refine_wm", passes=1, label="QuadFirst_s2")
    assert calls == [(run, 5000, "refine_wm", 1, "cpu")]
    meta = json.loads((tmp_path / "exams/work/QuadFirst_s2_5000.json").read_text())
    assert (meta["run"], meta["life"], meta["passes"]) == ("Quad_s2", "QuadFirst_s2", 1)
    with pytest.raises(ValueError, match="distinct --label"):
        E.evaluate(tmp_path, run.name, [5000], "refine_wm", passes=2, label="QuadFirst_s2")
    cfg.update(court=E.ENV, env=dict(kind="watch"), online=dict(steps=240000))
    info.update(schedule="sequence")
    (run / "info.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="last court tick"):
        E.evaluate(tmp_path, run.name, [130000])

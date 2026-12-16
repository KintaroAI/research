"""CPU checks for common forecast evaluation. Small recordings use only the working seed."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import clip_eval as C
import forecast_eval as F
import latent_wm as L
import wm_measures as W


@pytest.fixture(scope="module")
def exam():
    config = Path(__file__).resolve().parents[1] / "configs/W1_discs.json"
    env = json.loads(config.read_text())["env"]
    return W.Exam(env, seed=W.WORK_SEED, copies=2, ticks=200, starts=(63, 99))


@pytest.mark.parametrize("block", [4, 8, 16])
def test_score_matches_project_readers_and_final_repaint(tmp_path, exam, block):
    torch.manual_seed(5)
    model = L.Model(dict(window=24 + block, clip=4, joint=1, block=block, tokens=16,
                         code=4, depth=4, d_model=16, layers=1, heads=2))
    L.save(model, tmp_path / "ckpt_00035000.pt")
    adapter = F.load_adapter(tmp_path, 35000, device="cpu")
    e, s = exam.regular()
    data, meta = F.score(adapter, exam, batch=len(e), workers=2)
    fd, _ = W.dreams(adapter, exam, e, s, 100)
    idx = np.asarray(F.TICKS) - 1
    d, found, kinds = W.read_things(exam, e, s, fd)
    assert meta["activity"] == C.variation(fd[:, :8])
    np.testing.assert_array_equal(data["dist"], d[..., idx])
    np.testing.assert_array_equal(data["found"], found[..., idx])
    np.testing.assert_array_equal(data["kinds"], kinds)
    for name, actual in zip(("cdist", "cfound", "area"), C.centres(exam, e, s, fd, F.TICKS)):
        np.testing.assert_allclose(data[name], actual, rtol=1e-6)
    np.testing.assert_array_equal(data["straight"], W.on_course(exam, e, s, 100)[1][..., idx])
    np.testing.assert_array_equal(data["truth"][..., -1, :], exam.positions(e, s + 100)[0])
    real = W.real(exam, e, s, 100)[0]
    np.testing.assert_array_equal(data["sq"], W.sq(fd, real)[:, idx])
    np.testing.assert_array_equal(data["rmse"], np.sqrt(data["sq"] / 64**2))
    control = C.controls(adapter.model, exam, e, s, fd[:, :16])
    np.testing.assert_array_equal(data["zero_sq"][:, :2], control["still_sq"][:, [7, 15]])
    zero = data["zero_found"] & (data["zero_dist"] <= W.HOLD)
    np.testing.assert_array_equal(zero[data["kinds"] == "food"].mean((0, 1))[:2], control["still_held"])
    adapter.close()


def test_behind_ahead_and_cross_course_errors():
    shift = np.array([[[[-3, 2], [4, -1], [5, 5]]]])
    along, aside = F.movement(shift, np.array([[[1.5, 0]]]), np.array([[[True, True, False]]]))
    np.testing.assert_equal(along, [[[-3, 4, np.nan]]])
    np.testing.assert_equal(aside, [[[2, 1, np.nan]]])


def test_closed_seed_and_short_exam_are_rejected_before_reading():
    assert set(F.EXAMS.values()) == {1001, 3001, 3002, 3003}
    with pytest.raises(ValueError, match="open disc exams"):
        F.prepare(SimpleNamespace(seed=W.FINAL_SEED))
    with pytest.raises(ValueError, match="future frames"):
        F.prepare(SimpleNamespace(seed=1001, kind="watch", regular=lambda: (None, np.array([63])), T=163))


def test_optional_adapter_exit(monkeypatch):
    args = []
    module = SimpleNamespace(Latent=lambda run, **kw: args.append((run, kw)))
    monkeypatch.setattr(F.importlib, "import_module", lambda name: module)
    F.load_adapter("Refine_s1", 60000, "refine_wm", device="cpu")
    F.load_adapter("Refine_s1", 60000, "refine_wm", passes=2, device="cpu")
    assert args == [("Refine_s1", dict(step=60000, device="cpu")),
                    ("Refine_s1", dict(step=60000, device="cpu", passes=2))]


def test_resume_requires_matching_metadata_and_intact_npz(tmp_path):
    base = tmp_path / "work/Four_s1_60000"
    meta = dict(run="Four_s1", step=60000, passes=4, frames="example", ticks=list(F.TICKS))
    assert not F.complete(base, meta)
    F.save(base, dict(ticks=F.TICKS), meta)
    assert F.complete(base, meta)
    with pytest.raises(ValueError, match="distinct --label"):
        F.complete(base, dict(meta, passes=1))
    base.with_suffix(".npz").write_bytes(b"truncated")
    assert not F.complete(base, meta)


def test_follow_requires_later_metric_or_successful_exit(tmp_path, monkeypatch):
    run = tmp_path / "Four_s1"
    run.mkdir()
    log = run / "metrics.jsonl"
    log.write_text('{"step": 5000}\n')
    events = [lambda: log.write_text('{"step": 6000}\n'), lambda: run.with_suffix(".status").write_text("0")]
    monkeypatch.setattr(F.time, "sleep", lambda seconds: events.pop(0)())
    F.wait_for_step(run, 5000, 60000)
    assert len(events) == 1
    F.wait_for_step(run, 60000, 60000)
    assert not events

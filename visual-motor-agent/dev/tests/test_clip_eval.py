"""Small CPU checks for recording, reference comparisons and the vm-00156 decision."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
DEV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEV))
import clip_eval as C
import clip_activity as A
import clip_tables as T


def test_wait_for_save_to_close(tmp_path):
    run = tmp_path / "Clip_s1"
    run.mkdir()
    log = run / "metrics.jsonl"
    log.write_text('{"step": 35000}\n')
    assert C.latest_closed(run) < 35000
    log.write_text('{"step": 36000}\n')
    assert C.latest_closed(run) >= 35000
    log.write_text('{"step": 60000}\n')
    assert C.latest_closed(run) < 60000
    run.with_suffix(".status").write_text("0\n")
    assert C.latest_closed(run) == 60000
    run.with_suffix(".status").write_text("1\n")
    with pytest.raises(RuntimeError):
        C.latest_closed(run)


def test_paired_rule_not_a_grand_mean():
    d = np.full((4, 2), .03)
    d[3] = -1
    assert T.verdict(d) == "ahead" and T.verdict(-d) == "behind"
    d[2, 0] = .029
    assert T.verdict(d) == T.verdict(-d) == "unresolved"
    d[1] = np.nan
    with pytest.raises(ValueError):
        T.verdict(d)


def test_checkpoint_headers(capsys):
    T.table("By checkpoint", ["Model", *C.STEPS], [["Clip", *range(6)]])
    lines = capsys.readouterr().out.splitlines()
    assert lines[2] == "| Model | 35000 | 40000 | 45000 | 50000 | 55000 | 60000 |"
    assert lines[2].count("|") == lines[4].count("|")


def test_frame_joint_comparison(tmp_path):
    one, four, control = (tmp_path / name for name in ("one", "four", "control"))
    assert C.run_folders(four, one) == dict(BW=one, Clip=four, Joint=four, SD=one)
    assert C.run_folders(control, one, four) == dict(BW=one, Frame=control, Clip=four, Joint=four)
    values = dict(BW=.4, Frame=.45, Clip=.35, Joint=.55)
    assert T.interaction(values) == pytest.approx(.15)
    values.update(Frame=.6)
    assert T.interaction(values) == pytest.approx(0.)


def test_swapped_models_and_seed_rule(tmp_path):
    base, clips, old, new = (tmp_path / str(i) for i in (154, 156, 157, 158))
    assert C.MODELS[158] == {"Swap": (1, 1), "Eight": (8, 1)}
    assert C.run_folders(new, base, clips, old) == dict(Frame=old, Swap=new, Joint=clips, Eight=new)
    with pytest.raises(ValueError):
        C.run_folders(new, base, frames=old)
    gaps = np.full((4, 2), .03)
    gaps[0, 0] = gaps[1, 1] = -.9
    assert T.seed_pattern(gaps) == T.seed_pattern(-gaps) == "recurs"
    gaps[:, 1] *= -1
    assert T.seed_pattern(gaps) == T.seed_pattern(-gaps) == "reverses"
    gaps[2, 1] = -.029
    assert T.seed_pattern(gaps) == "unresolved"
    gaps[0] = np.nan
    with pytest.raises(ValueError):
        T.seed_pattern(gaps)


def test_area_when_every_disc_is_missing(capsys):
    # Two discs, two starts, two ticks. Detections only at tick 1.
    area = np.array([[[.8, 1.], [1.1, .9]], [[1.8, 1.], [1.2, 1.]]])
    seen = np.zeros_like(area, dtype=bool)
    seen[0, :, 0] = True
    values = T.area_by_tick(area, seen)
    np.testing.assert_allclose(values, [.95, np.nan])
    T.table("Area", [1, 2], [values])
    assert "| 0.9500 | — |" in capsys.readouterr().out


def test_variation_counts_scenes_not_spatial_patterns():
    repeated = torch.arange(8).reshape(1, 2, 2, 2).repeat(3, 1, 1, 1)
    assert A.spread(repeated) == 0 and A.distinct(repeated) == 1
    varied = repeated + torch.tensor([-1, 0, 1])[:, None, None, None]
    assert A.spread(varied) == pytest.approx(np.sqrt(2 / 3))
    assert A.distinct(varied) == 3


@pytest.mark.parametrize("clip, control", [(4, "loop"), (1, "still"), (8, "loop")])
def test_zero_residual_and_perfect_reconstruction(tmp_path, clip, control):
    torch.manual_seed(1)
    env = json.loads((DEV / "configs/W1_discs.json").read_text())["env"]
    assert C.W.FINAL_SEED not in C.EXAMS.values()
    ex = C.W.Exam(env, seed=123, copies=2, ticks=180, starts=(70, 108, 151))
    e, s = ex.regular()
    m = C.L.Model(dict(window=32, clip=clip, joint=1, block=8, tokens=16, code=4, depth=4, d_model=16, layers=1, heads=2))
    C.L.save(m, tmp_path / "ckpt_final.pt")
    adapter = C.L.Latent(tmp_path, device="cpu")
    width = max(4, clip)
    x = ex.frames[e[:, None], s[:, None] + np.arange(1 - width, 1)]
    _, found, area = C.centres(ex, e, s - width, x, range(1, width + 1))
    assert found.all()
    np.testing.assert_allclose(area, 1.)
    # A last-frame-only guess receives exactly half on the balanced pairs.
    pairs = C.matched(ex)
    assert pairs[0].size
    assert C.TW.share(*C.TW.side(pairs[0][:, -1], *pairs[1:3])) == .5
    a, meta = C.score(adapter, ex, pairs)
    assert a["dist"].shape == (4, len(e), C.H)
    np.testing.assert_array_equal(a["sq"], a[control + "_sq"])
    assert a["rec_dist"].shape == (4, len(e), width)
    np.testing.assert_array_equal(a["still_sq"][:, width-1::width], a["loop_sq"][:, width-1::width])
    base = tmp_path / "Clip_s1_35000"
    np.savez(base.with_suffix(".npz"), **a)
    base.with_suffix(".json").write_text(json.dumps(dict(meta, life="Clip_s1", step=35000)))
    course = C.W.on_course(ex, e, s, C.H)[1]
    row = T.read_one(base, course, C.fingerprint(ex), e, s)
    np.testing.assert_array_equal(row["over_" + control], np.ones(C.H))
    with pytest.raises(ValueError):
        T.read_one(base, course, "different world", e, s)

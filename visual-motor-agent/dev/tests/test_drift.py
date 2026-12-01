"""Task 00150 (vm-00137): a finer reader of a disc's place and the drift part of wm_measures.py (no card).

The finer reader places a real frame's disc to a few hundredths of a pixel and reads a known fraction of a pixel; the
world itself does not drift; a still frame falls behind by the disc's whole speed; a dream shifted by a known amount
reads as that drift; the rulers' shifts are the old floors' distances; the tables stay tables."""
import json
import os
import sys

import numpy as np
import pytest

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)

import wm_measures as W  # noqa: E402


@pytest.fixture(scope="module")
def exam():
    env = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))["env"]
    return W.Exam(env, seed=3001, copies=3, ticks=420, starts=(200, 300, 380))


def test_the_finer_reader_on_a_real_frame(exam):
    e, t = np.repeat(np.arange(3), 40), np.tile(np.arange(200, 240), 3)
    F = exam.frames[e, t]
    for th in exam.things(e, t):
        sh, gain = W.locate(F, th)
        fine, g = W.locate_fine(F, th, sh)
        d = np.hypot(fine[:, 0], fine[:, 1])
        assert (sh == 0).all() and (g >= gain - 1e-6).all()                           # never a worse place than the whole pixel's
        assert np.sqrt((d ** 2).mean()) < (0.06 if th["kind"] == "food" else 0.15) and d.max() < 1.0
    empty = W.locate_fine(F[:0], dict(th, B=th["B"][:0], pos=th["pos"][:0], rad=th["rad"][:0]), sh[:0])
    assert empty[0].shape == (0, 2)


def test_the_finer_reader_reads_a_fraction_of_a_pixel(exam):
    """The next real frame read with this tick's discs: the true shift is the disc's own step (1.5 and .75 px)."""
    e, t = np.repeat(np.arange(3), 40), np.tile(np.arange(200, 240), 3)
    step = W.wrap_delta(exam.positions(e, t + 1)[0], exam.positions(e, t)[0], float(exam.S))
    F = exam.frames[e, t + 1]
    for j, th in enumerate(exam.things(e, t)):
        sh, _ = W.locate(F, th)
        fine, _ = W.locate_fine(F, th, sh)
        whole = np.sqrt((np.hypot(*(sh - step[j]).T) ** 2).mean())
        err = np.sqrt((np.hypot(*(fine - step[j]).T) ** 2).mean())
        assert err < (0.06 if th["kind"] == "food" else 0.15) and err < whole / 3


def test_the_course_and_a_straight_past(exam):
    e, s = exam.regular()
    first, course, straight, kinds = W.on_course(exam, e, s, 16)
    assert first.shape == (4, len(e), 2) and course.shape == (4, len(e), 16) and kinds == ["food", "food", "poison", "poison"]
    assert (course[..., 1:] <= course[..., :-1]).all() and (straight <= course[..., 0]).all()   # once off its course, off for good
    assert course[..., 7].any() and straight.any() and not straight.all()
    S = float(exam.S)
    for b in range(1, W.DRIFT_PAST - 1):                                            # a straight past: the same step all the way back
        stp = W.wrap_delta(exam.positions(e, s - b)[0], exam.positions(e, s - b - 1)[0], S)
        assert np.abs(stp - first)[straight].max() < 1e-3


def test_the_world_does_not_drift_and_a_still_frame_does(exam):
    e, s = exam.regular()
    res, arrays = W.drift_part(W.TheWorld(), exam)
    assert res["ticks"] == 16 and res["fit"] == 8 and arrays["shift"].shape == (4, len(e), 16, 2)
    for k, lim in (("food", 0.03), ("poison", 0.06)):
        o = res["things"][k]
        assert o["found"] == o["n"] and o["held"][7] == 1.0 and o["off"][7] < 0.15
        assert abs(o["steady"]["along"]) < 0.01 and o["steady"]["across"] < lim and abs(o["steady"]["pace"] - 1.0) < 0.01
        assert set(res["floors"]) == {"seen2", "seen4", "copy"}
        c = res["floors"]["copy"][k]["steady"]                                      # the last real frame held still
        assert abs(c["pace"]) < 0.01 and abs(c["along"] + c["speed"]) < 0.01 and c["across"] < 0.05
        r2, r4 = res["straight"]["floors"]["seen2"][k]["steady"], res["straight"]["floors"]["seen4"][k]["steady"]
        assert r4["across"] < r2["across"] < 0.25 and abs(r2["pace"] - 1.0) < 0.05   # four frames give a finer heading than two
    still, _ = W.drift_part(W.Copy(), exam)                                           # read from the frames, a poison disc: 6 px in 8 ticks
    p = still["things"]["poison"]["steady"]
    assert abs(p["pace"]) < 0.05 and abs(p["along"] + p["speed"]) < 0.05


class Rolled:
    """A dream that is the world's own continuation with every frame rolled to the right by h // 2 px at dreamed tick h."""

    def dream_from(self, exam, e, s, H):
        f, b = W.TheWorld().dream_from(exam, e, s, H)
        return np.stack([np.roll(f[:, h], (h + 1) // 2, axis=-1) for h in range(H)], 1), b


def test_a_known_drift_is_read(exam):
    """The food discs (a poison disc shows the view's checker, so a poison disc rolled by an odd number of pixels is
    no poison disc to the reader: it is not found, and must not be given a place)."""
    res, arrays = W.drift_part(Rolled(), exam, H=8)
    e, s = exam.regular()
    first, course, _, kinds = W.on_course(exam, e, s, 8)
    want = np.arange(1, 9) // 2                                                       # px to the right at ticks 1 .. 8
    sh = arrays["shift"][:2]
    on = course[:2, :, 7]
    assert np.abs(sh[on][:, :, 0] - want).max() < 0.2 and np.abs(sh[on][:, :, 1]).max() < 0.2
    slope = float((np.arange(1, 9) * want).sum() / (np.arange(1, 9) ** 2).sum())      # the straight line through those shifts
    st = res["things"]["food"]["steady"]
    size = np.sqrt(st["along"] ** 2 + st["along_sd"] ** 2 + st["across"] ** 2)        # the root mean square of the whole error
    assert st["n"] == int(on.sum()) and abs(size - slope) < 0.03 and st["jitter"] < 0.4
    assert res["things"]["food"]["held"][7] == 0.0 and res["things"]["food"]["held"][2] == 1.0   # 4 px off at tick 8, 1 px at tick 3
    p = res["things"]["poison"]
    assert p["found"][0] == p["n"][0] and p["found"][1] < p["n"][1] and np.isnan(arrays["shift"][2:]).any()   # tick 1: not rolled


def test_the_rulers_are_the_old_floors(exam):
    e, s = exam.regular()
    for k in (2, 4):
        r = W.ruler_shift(exam, e, s, 8, k)
        old, _ = W.seen_things(exam, e, s, 8, k)
        assert np.allclose(np.hypot(r[..., 0], r[..., 1]), old, atol=1e-9)
    r = W.ruler_shift(exam, e, s, 8, 1)
    assert np.allclose(np.hypot(r[..., 0], r[..., 1]),
                       np.stack([exam.apart(W.seen_places(exam, e, s)[0], exam.positions(e, s + h)[0]) for h in range(1, 9)], -1))


def test_the_tables(exam, tmp_path, capsys):
    """Two scored folders (the world itself and a still frame stand in for lives), a place summary beside one."""
    for name, model in (("A", W.TheWorld()), ("B", Rolled())):
        res, _ = W.drift_part(model, exam)
        d = dict(drift=res, drift_warm=dict(ticks=8, past=8, things={"2": res["straight"]["things"], "8": res["straight"]["things"]},
                                            floors={"2": res["straight"]["floors"]["seen2"]}))
        os.makedirs(tmp_path / name)
        json.dump(d, open(tmp_path / name / "step_00060000_pair_work.json", "w"))
    one = {k: dict(med=0.03, rms=0.05, found=1.0) for k in ("food", "poison")}
    rul = {str(k): dict(things=res["floors"]["seen2"], straight=res["straight"]["floors"]["seen2"]) for k in (2, 4)}
    json.dump(dict(place=one, own=one, rulers=rul, own_rulers=rul), open(tmp_path / "A" / "step_00060000_place_work.json", "w"))
    W.drift_tables([str(tmp_path / "A") + ":the world", str(tmp_path / "B") + ":rolled"], pairs=["the world", "rolled"])
    text = capsys.readouterr().out
    lines = [x for x in text.split("\n") if x]
    assert all(x.startswith("| ") and x.endswith(" |") or x.startswith("|---") for x in lines)
    head = [x for x in lines if x.startswith("| A disc on its course")][0]
    assert "the world" in head and "rolled" in head and "a ruler through 2 frames" in head
    assert any("What the code keeps" in x for x in lines) and any("Shown only the last k real ticks" in x for x in lines)
    assert any(x.startswith("| How far two runs of one life differ (the world and rolled)") for x in lines)
    cells = [x for x in lines if x.startswith("| The food held within 2 px at dreamed tick 8 |")][0].split("|")
    assert cells[2].strip() == "1.000" and cells[3].strip() == ".000"                 # the world holds, the rolled dream is 4 px off
    with pytest.raises(ValueError, match="no drift part"):
        os.makedirs(tmp_path / "C")
        json.dump({}, open(tmp_path / "C" / "step_00060000_pair_work.json", "w"))
        W.drift_tables([str(tmp_path / "C")])


def test_a_slowed_world_is_refused_where_it_is_not_built():
    """Task 00154: the tools that read an exam tick by tick refuse a world with env.slow (their numbers would count in
    world ticks beside scores that count in ticks of the world not slowed); a world not slowed passes."""
    env = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))["env"]
    W.not_slowed(env, "anything")
    W.not_slowed(dict(env, slow=1), "anything")
    with pytest.raises(ValueError, match="slowed world"):
        W.not_slowed(dict(env, slow=4), "anything")
    with pytest.raises(ValueError, match="anchors"):
        W.anchors(dict(env, slow=4))

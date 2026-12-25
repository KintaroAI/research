"""Task 00446. Verify the two clocks, teacher attribution and examples."""
import numpy as np
import pytest

import cursorcold_media as media


def test_acquisition_is_first_crossing_during_practice_and_teachers_are_distinct():
    arms, readouts = {}, {}
    for name in reversed(media.ARMS):
        scores = {str(t): dict(held=dict(second=144 if name == "Mean" and t == 3000 else 143))
                  for t in media.TICKS}
        arms[name] = dict(practice=scores, acquisition=dict(first_144=3000 if name == "Mean" else None))
        if name != "Control":
            readouts[name] = {str(t): dict(empty=i) for i, t in enumerate(media.READOUT)}
            arms[name].update(readout=dict(readouts[name]), exposure=dict(reduced=0, mean_penalty=media.MEAN))
    summary = dict(number=431, arms=arms)
    assert tuple(media.students(summary, readouts)["arms"]) == media.ARMS
    arms["Ramp"]["acquisition"]["first_144"] = 0
    with pytest.raises(ValueError, match="acquisition"):
        media.students(summary, readouts)
    arms["Ramp"]["acquisition"]["first_144"] = None
    del arms["Ramp"]["readout"]["0"]
    with pytest.raises(ValueError, match="teacher-only"):
        media.students(summary, readouts)


def test_demonstration_signal_uses_real_movement_and_pre_update_errors(tmp_path, monkeypatch):
    assert {1, 19999, 20000, 20001, 100000} <= set(media.LESSONS)
    monkeypatch.setattr(media, "LESSONS", (1, 2))
    monkeypatch.setattr(media, "END", 2)
    for name in media.ARMS:
        path = tmp_path/"demos"/name
        path.mkdir(parents=True)
        data = dict(errors=np.array([[1, 2, 3], [4, 5, 6]], np.float32))
        if name != "Control":
            data.update(penalty=np.array([0., .5]), teacher_loss=np.array([[0., 0.], [1., 2.]]))
        np.savez(path/"stream.npz", **data)
    rows = media.lessons(tmp_path, [[0, 1, 1, 1], [1, 1, 2, 0]], [[3, 3], [3, 4]])
    assert [r["a"] for r in rows] == ["R", "C"]
    assert rows[0]["z"] == rows[1]["b"] == [1, 1, 3] and rows[1]["z"] == [1, 2, 4]
    assert rows[0]["loss"]["Control"] == {"observed": 3.}
    assert rows[0]["loss"]["Ramp"]["weight"] == 0.
    assert rows[1]["loss"]["Ramp"] == dict(observed=9., gap=3., weight=.5)


def test_ramp_is_constant_throughout_play():
    loss = np.zeros((3, 2), np.float32)
    penalty = np.full(3, media.MEAN, np.float32)
    rows = [dict(result="Clicked") for _ in range(3)]
    assert media.teach.attach(rows, "Ramp", penalty, loss, base=media.MEAN) == 0
    penalty[2] = .1
    with pytest.raises(ValueError, match="click history"):
        media.teach.attach(rows, "Ramp", penalty, loss, base=media.MEAN)


def test_film_selects_first_differing_completion_at_the_specified_age():
    ages = (f"p{media.END}", media.END)
    data = {a: {t: dict(empty=[dict(h=[1, 0]) for _ in range(396)],
                        block=[dict(h=[0]) for _ in range(360)]) for t in ages} for a in media.ARMS}
    data["Reward"][ages[0]]["empty"][0]["h"] = [0, 0]
    data["Mean"][ages[0]]["empty"][4]["h"] = [4, 7]
    data["Control"][ages[1]]["block"][71]["h"] = [3]
    data["Reward"][ages[1]]["block"][89]["h"] = [6]
    assert media.example(data, "empty", ages[0])[0] == 4
    assert media.example(data, "empty", ages[1])[0] == 0
    assert media.example(data, "block", ages[1])[0] == 17


def test_viewer_selects_practice_play_and_teacher_with_independent_clocks():
    s = media.template()
    assert s.count("__DATA__") == 1 and "__SAMPLES__" not in s and "<!-- " not in s
    assert "VM 00431" in s and "VM 00429" not in s and "Original teacher" not in s
    assert media.PAIR == ("Control", "Ramp") and 'compare("Control","Ramp")' in s
    assert len({media.shared.COLORS[n] for n in media.ARMS}) == 4
    assert 'new Option("Practice "+fmt(t),"p"+t)' in s and 'new Option("Play "+fmt(t),t)' in s
    assert 'frozen[name]["t"+t]' in s and 'const all=pairCounts()' in s
    for key in ("curve", "lessonTime", "signals", "role", "retention", "readout", "time", "streams", "tests"):
        assert s.count(f'id="{key}"') == 1

import numpy as np
import pytest

from cursorteach_retention import overlap


def test_turnover_despite_equal_counts():
    initial = np.array([1, 1, 0, 0, 0], bool)
    late = np.array([[1, 0, 1, 0, 1], [1, 0, 0, 1, 1], [0, 1, 1, 0, 1]], bool)
    data = overlap(initial, late)
    assert data["checks"] == [dict(retained=1, acquired=2)]*3
    assert data["all_three"] == dict(retained=0, acquired=1)
    assert data["any_check"] == dict(retained=2, acquired=3)


def test_requires_matching_layouts():
    with pytest.raises(ValueError):
        overlap(np.ones(4, bool), np.ones((3, 5), bool))


def test_student_and_teacher_score_sources(monkeypatch, tmp_path):
    import json
    import cursorteach_retention as study

    monkeypatch.setattr(study, "manifest", lambda root, pin: {})
    monkeypatch.setattr(study, "verified", lambda root, files, name: root/name)
    monkeypatch.setattr(study, "first_update", lambda folders, source: {})
    layouts = np.arange(360)
    original = layouts < 46
    late = layouts < 50
    ticks = study.TICKS[-3:]
    rows = {k: dict(scores={str(t): dict(block=dict(hit=50)) for t in ticks})
            for k in ("Constant", *study.LEARNERS)}
    (tmp_path/"summary.json").write_text(json.dumps(dict(arms=rows)))
    teachers = {"Slow": {str(t): dict(obstacles=46) for t in ticks}}
    (tmp_path/"teachers.json").write_text(json.dumps(teachers))
    practice = tmp_path/"practice"
    for name in rows:
        folder = (practice/"arms/Explorer" if name == "Constant" else tmp_path/"arms"/name)/"forecasts"
        folder.mkdir(parents=True)
        np.savez(folder/"block_0.npz", starts=layouts, hit=original)
        for t in ticks:
            np.savez(folder/f"block_{t}.npz", starts=layouts, hit=late)
    folder = tmp_path/"teachers/Slow"
    folder.mkdir(parents=True)
    for t in ticks:
        np.savez(folder/f"block_{t}.npz", starts=layouts, hit=original)
    study.run(tmp_path, practice)
    result = json.loads((tmp_path/"retention.json").read_text())["arms"]
    assert result["Slow"]["all_three"] == dict(retained=46, acquired=4)
    assert result["SlowTeacher"]["all_three"] == dict(retained=46, acquired=0)

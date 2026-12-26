"""Task 00479. Alignment by maze, live comparisons and separate teacher probes."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

import mazementor_media as media
import mazecursor as maze


def fixture():
    lights = maze.strip.lights(2*32, 47901)[:, 0].reshape(2, 32, 8, 8)
    starts = np.array([[0, 1, 64], [1, 2, 128]])
    plan = dict(starts=starts, lights=lights)
    lives = {}
    for name, routes in (("Frozen", [[3, 4], [3, 4]]),
                         ("Learn", [[1]*32, [3, 4]]), ("Student", [[3, 4], [1]*32])):
        fields = {k: [] for k in ("game", "step", "before", "actual", "hit", "timeout", "actions", "policy", "outcome")}
        for j, route in enumerate(routes):
            state = starts[j]
            for t, a in enumerate(route):
                cell, goal, wall = state
                actual = (maze.move(cell, a, wall), goal, wall)
                lamp = lights[j, t]
                row = dict(game=j, step=t, before=state, actual=actual, hit=a == 4, timeout=t == 31, actions=a,
                           policy=maze.frame(state, a, lamp), outcome=maze.frame(actual, a, lamp))
                state = actual
                for key in fields:
                    fields[key].append(row[key])
        lives[name] = {k: np.asarray(v) for k, v in fields.items()}
    return plan, lives


def test_native_frames_align_locally_and_stop_at_reset():
    plan, lives = fixture()
    groups = media.spans(lives)
    row = media.game(plan, lives, groups, 1)
    assert row["Student"]["n"] == 32 and row["Learn"]["n"] == 2
    assert row["Learn"]["start"] == 32 and row["Student"]["start"] == 2
    assert "Teacher" not in row
    for name in media.PLAY:
        data = lives[name]
        track = row[name]
        pixels = np.asarray(Image.open(BytesIO(base64.b64decode(track["pixels"])))).reshape(-1, 3, 64, 64)
        for k, panel in enumerate(pixels):
            i = track["start"]+k
            lamp = plan["lights"][1, k]
            np.testing.assert_array_equal(panel[0], maze.frame(data["before"][i], data["actions"][i], lamp))
            np.testing.assert_array_equal(panel[1], data["outcome"][i])
            np.testing.assert_array_equal(panel[2], maze.frame(data["actual"][i], data["actions"][i], lamp))
            assert track["exact"][k]
    del groups["Frozen"][1]
    assert "Frozen" not in media.game(plan, lives, groups, 1)


def test_gains_and_losses_open_on_first_split():
    plan, lives = fixture()
    groups = media.spans(lives)
    marks = media.cases(lives, groups, 2)
    assert marks["Student rescues"] == 0
    assert marks["Student loses"] == 2
    assert marks["Last student hit"] == 1
    chapters = list(media.story(marks, lives, groups))
    assert len(chapters) == 64 and chapters[0][:3] == ("Student loses", 1, 0)
    assert media.scene(plan, lives, groups, *chapters[-1][:3]).image.size == (1280, 720)


def test_held_includes_teacher_and_checks_navigation(tmp_path):
    start = np.array([[0, 1, 64]])
    roots = {"Learn": tmp_path/"control", "Teacher": tmp_path/"Teacher", "Student": tmp_path/"Student"}
    held = {}
    for arm, folder in roots.items():
        held[arm] = {}
        (folder/"eval").mkdir(parents=True)
        np.savez(folder/"eval/probes.npz", starts=start)
        for tick in media.TICKS:
            dest = folder/f"eval/{1000000+tick}"
            dest.mkdir()
            np.savez(dest/"predictions.npz", hit=[2], actions=[[3, 4]], after=[[[1, 1, 64], [1, 1, 64]]])
            held[arm][str(tick)] = {k: 1 for k, _, _ in media.FIELDS}
    result = media.held(tmp_path, roots["Learn"], {"held": held})
    assert result["results"]["Teacher"]["500"]["routes"][0]["cells"] == [0, 1, 1]
    held["Teacher"]["500"]["solved"] = 0
    with pytest.raises(ValueError, match="navigation"):
        media.held(tmp_path, roots["Learn"], {"held": held})


def test_offline_viewer_separates_the_three_test_predictors():
    plan, lives = fixture()
    groups = media.spans(lives)
    page = media.dashboard(plan, lives, groups, {}, 2, {"Opening": 0}, {})
    d = json.loads(page.split('id="payload" type="application/json">')[1].split('</script>')[0])
    assert d["play"] == ["Frozen", "Learn", "Student"]
    assert d["test"] == ["Learn", "Student", "Teacher"]

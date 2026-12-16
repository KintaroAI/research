"""Matched court checkpoints, paired exits and the paddle hit/miss views."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import court_media as M


def records(tmp_path):
    steps = [10000, 70000, 120000]
    data = dict(steps=steps, ticks=M.TICKS)
    roots = M.parse_roots(tmp_path, [f"Single={tmp_path / 'archive'}", "QuadSecond"])
    exam, seed, save, tick = np.indices((4, 2, len(steps), 5))
    for arm, root in roots.items():
        data[arm + "_ball"] = (exam + seed * 9 + save + tick) / 24
        data[arm + "_paddle"] = 1 - data[arm + "_ball"]
        data[arm + "_line"] = (exam + tick) / 12
        data[arm + "_line_paddle"] = .2 + data[arm + "_line"]
        for j in range(2):
            for k, step in enumerate(steps):
                life = f"{arm}_s{j+1}"
                run, module, passes = ("Quad", "refine_wm", 2) if arm == "QuadSecond" else ("Single", "latent_wm", 1)
                path = root / "exams/spare3001" / f"{life}_{step}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                held = {kind: data[f"{arm}_{kind}"][1, j, k].tolist() for kind in ("ball", "paddle")}
                meta = dict(life=life, run=f"{run}_s{j+1}", module=module, passes=passes, held=held, domain="court",
                            starts=256, step=step, exam="spare3001", seed=3001, training_seed=j+1, frames="mark",
                            ticks=list(M.TICKS))
                path.write_text(json.dumps(meta))
    return data, roots


def test_selected_saves_average_exams_and_keep_seed_and_exit(tmp_path):
    data, roots = records(tmp_path)
    steps = [70000, 120000]
    scores, line, models = M.collect(data, roots, steps, "mark")
    assert scores["Single"].shape == (2, 2, 2, 5)
    np.testing.assert_allclose(scores["Single"][1, 0, 0], (1.5 + 9 + 1 + np.arange(5)) / 24)
    np.testing.assert_allclose(scores["QuadSecond"][0, 1, 1], 1 - (1.5 + 2 + np.arange(5)) / 24)
    np.testing.assert_allclose(line[0], (1.5 + np.arange(5)) / 12)
    np.testing.assert_allclose(line[1], line[0] + .2)
    assert models["Single", 1] == (tmp_path / "archive/Single_s1", "latent_wm", 1)
    assert models["QuadSecond", 2] == (tmp_path / "Quad_s2", "refine_wm", 2)
    assert M.ENV["kind"] == "breakout"
    M.checkpoints(scores, line, steps, tmp_path / "checkpoints.png")
    M.forecast(scores, line, steps, tmp_path / "forecast.png")
    for path in (tmp_path / "checkpoints.png", tmp_path / "forecast.png"):
        with Image.open(path) as image:
            assert image.width <= 960 and path.stat().st_size <= 200000


def test_refuse_wrong_domain_unpaired_model_or_inconsistent_scores(tmp_path):
    data, roots = records(tmp_path)
    steps = data["steps"]
    with pytest.raises(ValueError):
        M.collect(data, roots, [35000], "mark")
    path = tmp_path / "exams/spare3001/QuadSecond_s2_120000.json"
    original = json.loads(path.read_text())
    for wrong in ({"domain": "discs"}, {"frames": "bad"}, {"training_seed": 1}, {"passes": 4}):
        path.write_text(json.dumps(dict(original, **wrong)))
        with pytest.raises(ValueError):
            M.collect(data, roots, steps, "mark")
    path.write_text(json.dumps(original))
    for field in ("ball", "paddle", "line"):
        key = f"QuadSecond_{field}"
        changed = data[key].copy()
        changed[1, 1, -1, 0] /= 2
        with pytest.raises(AssertionError):
            M.collect({**data, key: changed}, roots, steps, "mark")


def test_full_movie_and_two_fixed_crops_share_timing(tmp_path, monkeypatch):
    e, s = [0, 0, 1, 2], [1, 2, 3, 4]
    state = {"hit": np.zeros((3, 24), bool), "miss": np.zeros((3, 24), bool)}
    state["hit"][0, 16] = state["miss"][2, 18] = True
    frames = np.broadcast_to(np.arange(64, dtype=np.uint8), (3, 24, 64, 64))
    exam = SimpleNamespace(state=state, frames=frames)
    arms = ("Single", "Two")
    preds = {(arm, seed): np.broadcast_to((np.arange(1, 101, dtype=np.uint8) + 10 * seed + n)[None, :, None, None],
                                          (4, 100, 64, 64)) for n, arm in enumerate(arms) for seed in (1, 2)}
    fit = M.R.fit

    def verify(im, path):
        pixels = np.asarray(im)
        for x, start in ((126, 24), (542, 8)):
            assert pixels[150, x, 0] == start and pixels[150, x+99, 0] == start + 39
            for row in range(4):
                y = 150 + 85 * (row + 1)
                assert pixels[y, x, 0] == start
                expected = np.array([8, 14, 16]) + (row // 2 + 1) * 10 + row % 2
                np.testing.assert_array_equal(pixels[y, x+103*np.arange(1, 4), 0], expected)
        fit(im, path)

    monkeypatch.setattr(M.R, "fit", verify)
    path = tmp_path / "turn.png"
    M.strip(exam, e, s, preds, arms, 60000, path)
    assert path.stat().st_size <= 200000

    def capture(exam, copies, starts, columns, real, hold, **kw):
        assert real == 24 and hold == 10
        yield copies, starts, columns

    monkeypatch.setattr(M.V, "frames", capture)
    clips = list(M.movie_frames(exam, e, s, ["flight", "hit", "flight", "miss"], preds, arms, 60000))
    assert len(clips) == 4
    for i, (copies, starts, columns) in enumerate(clips):
        assert copies == [e[i]] * 2 and starts == [s[i]] * 2
        for arm, pair in columns:
            for j in range(2):
                np.testing.assert_array_equal(pair[j], preds[arm, j+1][i])

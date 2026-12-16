"""Paired exams, decoding exits and scene order in the shared 100-tick figures."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import forecast_media as M


def records(root, arm, run, module, passes, steps):
    e = np.repeat(np.arange(M.W.COPIES), len(M.W.STARTS))
    s = np.tile(M.W.STARTS, M.W.COPIES)
    kinds = np.array(["food", "poison", "food", "poison"])
    for i, (exam, exam_seed) in enumerate(M.EXAMS.items()):
        folder = root / "exams" / exam
        folder.mkdir(parents=True, exist_ok=True)
        for seed in (1, 2):
            for step in steps:
                life = f"{arm}_s{seed}"
                path = folder / f"{life}_{step}"
                n = i + 10 * seed + step // 5000
                dist = np.full((4, len(e), 5), 3.)
                dist[0, :n, 0] = 2
                dist[2, :, 1] = 1
                dist[1, :, -1] = 0
                found = np.ones_like(dist, dtype=bool)
                found[0, 0] = False
                line = np.full_like(dist, 4.)
                line[:, :64] = 2
                held = M.W.hold_summary(dist, found, kinds)
                meta = dict(life=life, run=f"{run}_s{seed}", step=step, seed=exam_seed, training_seed=seed,
                            exam=exam, module=module, passes=passes, ticks=list(M.F.TICKS),
                            starts=len(e), frames=f"mark{i}", held={k: v["held"] for k, v in held.items()})
                path.with_suffix(".json").write_text(json.dumps(meta))
                np.savez(path.with_suffix(".npz"), ticks=M.F.TICKS, e=e, s=s, kinds=kinds,
                         found=found, dist=dist, line_dist=line)


def test_cross_experiment_series_and_early_exits(tmp_path):
    archive = tmp_path / "archive"
    steps = [35000, 60000]
    roots = M.parse_roots(tmp_path, [f"Eight={archive}", "Early"])
    records(archive, "Eight", "Eight", "latent_wm", 1, steps)
    records(tmp_path, "Early", "Four", "refine_wm", 2, steps)
    scores, line, models, mark = M.collect(roots, steps)
    assert mark == "mark1"
    assert models["Eight", 2] == (archive / "Eight_s2", "latent_wm", 1)
    assert models["Early", 1] == (tmp_path / "Four_s1", "refine_wm", 2)
    # Mean exam index 1.5, first disc missed at one start, 512 food discs in all.
    np.testing.assert_allclose(scores["Early"][:, :, 0, 0], (np.array([[17, 22], [27, 32]]) + .5) / 512)
    np.testing.assert_array_equal(scores["Eight"][:, :, 0, 1], .5)
    np.testing.assert_array_equal(scores["Early"][:, :, 1, -1], .5)
    np.testing.assert_array_equal(line, .25)
    M.checkpoints(scores, line, steps, tmp_path / "checkpoints.png")
    M.forecast(scores, line, steps, tmp_path / "forecast.png")
    for path in (tmp_path / "checkpoints.png", tmp_path / "forecast.png"):
        with Image.open(path) as im:
            assert im.width <= 960 and path.stat().st_size <= 200 * 1024

    path = tmp_path / "exams/spare3001/Early_s2_60000.json"
    meta = json.loads(path.read_text())
    for wrong, message in [({"run": "Four_s1"}, "Wrong training"), ({"training_seed": 1}, "Wrong training"),
                           ({"passes": 4}, "decoding"),
                           ({"frames": "other"}, "Unmatched exam")]:
        path.write_text(json.dumps(dict(meta, **wrong)))
        with pytest.raises(ValueError, match=message):
            M.collect(roots, steps)


def test_movie_keeps_paired_seeds_and_scores_the_selected_exit(tmp_path, monkeypatch):
    def load(run, step, module, passes, device):
        assert step == 60000 and device == "cpu"
        assert module == ("latent_wm" if run.name.startswith("Eight") else "refine_wm")
        return SimpleNamespace(key=f"{run.name}/{passes}", close=lambda: None)

    def dreams(adapter, exam, e, s, horizon):
        assert horizon == 100
        return np.array([f"{adapter.key}/{start}" for start in s]), None

    def capture(exam, e, s, columns, real, hold, **kwargs):
        assert real == 24 and hold == 10
        yield e, s, columns

    monkeypatch.setattr(M.F, "load_adapter", load)
    monkeypatch.setattr(M.W, "dreams", dreams)
    monkeypatch.setattr(M.V, "frames", capture)
    arms = ["Eight", "Early"]
    specs = [("Eight", "latent_wm", 1), ("Four", "refine_wm", 2)]
    models = {(arm, seed): (tmp_path / f"{run}_s{seed}", module, passes)
              for arm, (run, module, passes) in zip(arms, specs) for seed in (1, 2)}
    e, s = [0, 0, 1, 1], [200, 1075, 200, 325]
    preds = M.predictions(models, 60000, None, e, s)
    scenes = list(M.movie_frames(None, e, s, preds, arms, 60000))
    assert len(scenes) == 4
    for (copies, starts, columns), world, start in zip(scenes, e, s):
        assert copies == [world] * 2 and starts == [start] * 2
        assert [arm for arm, _ in columns] == arms
        for (_, pair), (run, _, passes) in zip(columns, specs):
            assert pair.tolist() == [f"{run}_s{seed}/{passes}/{start}" for seed in (1, 2)]

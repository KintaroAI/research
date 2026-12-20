"""Check assignment bins, checkpoint ordering and matched movie scenes."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import joint_long_media as V


@pytest.mark.parametrize("seed", [1, 2])
def test_assignment_intervals_by_draw_time_and_world(seed, monkeypatch):
    monkeypatch.setattr(V, "START", 4000)
    monkeypatch.setattr(V, "END", 28000)
    starts = np.repeat(np.arange(28000-31)[:, None], 8, axis=1)
    choice = V.M.labels(seed, starts)
    choice[:500] = 2
    # The last draw before resumption is excluded. Mixed windows are never counted.
    choice[4000-32] ^= 1
    choice[4000-31:4000] ^= 1
    choice[16000-32, 0] ^= 1
    starts[-1, 3] = 100
    choice[-1, 3] = 2-seed
    error = np.stack([choice % 2, 1-choice % 2], -1)
    rows = V.breaks(seed, starts, choice, error)
    first, second = V.ROUTES[seed-1], V.ROUTES[2-seed]
    np.testing.assert_array_equal(rows[first, "New"], [[5907, 5907], [0, 0]])
    np.testing.assert_array_equal(rows[second, "New"], [[5907, 5907], [1, 0]])
    np.testing.assert_array_equal(rows[first, "Replay"], [[41349, 41350], [0, 1]])
    np.testing.assert_array_equal(rows[second, "Replay"], [[41349, 41348], [0, 0]])
    error[4000-31, 0] = error[4000-31, 0, ::-1]
    with pytest.raises(AssertionError, match="raw winners"):
        V.breaks(seed, starts, choice, error)


def test_charts_include_original_scores_and_validate_later_phases(tmp_path, monkeypatch):
    known, joint, out = [tmp_path/s for s in ("known", "joint", "out")]
    for root, start, rules in ((known, "Cold", ["Known"]), (joint, "Cold", ["C"]), (out, "Long", V.RULES)):
        root.mkdir()
        data = dict(ticks=[8, 16, 32], scores={}, phases={})
        for rule in rules:
            for seed in (1, 2):
                run = f"{start}{rule}_s{seed}"
                base = (.3 if rule == "C" else .2) + (.1 if start == "Cold" else 0)
                def pair(v):
                    return dict(court=dict(ball=[0, v, 1]), discs=dict(food=[0, v/2, 1]))
                data["scores"][run] = {str(t): pair(base+i/100) for i, t in enumerate(V.M.checkpoints(start))}
                data["phases"][run] = dict(court=pair(base+(1+seed)/100), discs=pair(base+(4-seed)/100))
        (root/"skills.json").write_text(json.dumps(data))
    rates = V.scores(out, known, joint)
    np.testing.assert_allclose(rates["discs", 1, "C"], np.array([45, 30, 31, 32, 33, 34, 35])/200)
    np.testing.assert_allclose(rates["court", 2, "Known"], np.array([35, 20, 21, 22, 23, 24, 25])/100)
    sample = {(d, label): (np.full(15, 42000), np.array([0, 1, 2100, 2101, 42000]*3))
              for d in V.ROUTES for label in ("New", "Replay")}
    monkeypatch.setattr(V, "assignments", lambda p: {1: sample, 2: sample})
    V.render(out, None, None, known, joint, out/"images", charts_only=True)
    assert not (out/"videos").exists()
    for name in ("assignments", "forecasts"):
        path = out/"images"/f"{name}.png"
        with Image.open(path) as chart:
            assert chart.width == 960 and path.stat().st_size < 200000
    data["phases"]["LongC_s2"]["court"]["court"]["ball"][1] += .01
    (out/"skills.json").write_text(json.dumps(data))
    with pytest.raises(AssertionError):
        V.scores(out, known, joint)


def test_movie_selects_same_origins_across_endpoints(monkeypatch):
    exam = SimpleNamespace(seed=1001, regular=lambda: (np.zeros(4, int), [200, 325, 450, 575]))
    marks = {d: {"work": "ok"} for d in V.ROUTES}
    monkeypatch.setattr(V.E, "exam_for", lambda env, name: exam)
    monkeypatch.setattr(V.E, "fingerprint", lambda e: "ok")
    monkeypatch.setattr(V, "replay", lambda root, run, *a: [(root, run)]*4)
    monkeypatch.setattr(V, "scene", lambda *a: [a])
    rates = {(d, 1, r): [i/10, i/5] for d in V.ROUTES for i, r in enumerate(V.RULES, 1)}
    scenes = list(V.movie("out", "oldK", "oldC", marks, rates))
    assert scenes == [(exam, d, 0, t, step, forecasts, values)
                      for d in ("court", "discs") for t in (200, 325, 450, 575)
                      for step, forecasts, values in [
                          (60000, [("oldK", "ColdKnown_s1"), ("oldC", "ColdC_s1")], [.1, .2]),
                          (240000, [("out", "LongKnown_s1"), ("out", "LongC_s1")], [.2, .4])]]
    assert len(scenes)*len(V.TIMELINE)/V.FPS == 64


def test_scene_orders_and_labels(monkeypatch):
    labels = []
    original = V.ImageDraw.ImageDraw.text
    def capture(draw, xy, label, **kwargs):
        labels.append(label)
        return original(draw, xy, label, **kwargs)
    monkeypatch.setattr(V.ImageDraw.ImageDraw, "text", capture)
    truth = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None, None], (1, 256, 64, 64))
    exam = SimpleNamespace(kind="breakout", S=64, frames=truth, state={"live": np.zeros((1, 256), bool)})
    paths = [SimpleNamespace(choice=i, frames=truth[0, j:j+32]) for i, j in enumerate((1, 41))]
    for frame, h in zip(V.scene(exam, "court", 0, 200, 240000, paths, [.71, .69]), V.TIMELINE, strict=True):
        assert frame.shape == (720, 1280, 3)
        expected = [200+h, h, 40+h] if h else [200]*3
        np.testing.assert_array_equal(frame[300, [42, 450, 858], 0], expected)
    assert {"World label    /    Half A", "Recent error    /    Half B", "71.00% at +16", "69.00% at +16"} <= set(labels)

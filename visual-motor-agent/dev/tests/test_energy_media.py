"""Read the event charts, checkpoint order and displayed movie panels independently."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import energy_media as V


def repeated(steps):
    return np.broadcast_to(np.arange(steps-31)[:, None], (steps-31, 8))


@pytest.mark.parametrize("seed", [1, 2])
def test_pure_visits_ignore_mixed_windows_and_joint_training_counts_once(seed):
    starts = repeated(24000)
    world = V.M.labels(seed, starts)
    raw = 1-world
    # Choices on the first 31 observations of visits are outside the test.
    raw[starts % 2000 >= 1969] ^= 1
    choice = raw.copy()
    choice[:500] = 2
    choice[2000:3969, 0] ^= 1
    errors = np.stack([raw, 1-raw], axis=-1)
    rows, minimum = V.visits("Cold", seed, starts, choice, errors)
    assert minimum == 1
    first, second = seed-1, 2-seed
    np.testing.assert_array_equal(rows[:, 0, 0], [[0, 1, 0], [1, 0, 0]])
    expected = np.zeros(3)
    expected[2], expected[second] = 500/1969, 1469/1969
    np.testing.assert_allclose(rows[first, 1, 0], expected)
    np.testing.assert_array_equal(rows[second, 1, 0], rows[first, 0, 0])
    np.testing.assert_array_equal(rows[:, 0, 1:], rows[:, 1, 1:])
    # The same inverted roles fail when the previous mapping is required.
    assert V.visits("Warm", seed, starts, choice, errors)[1] == 0
    errors[-1, -1] = errors[-1, -1, ::-1]
    with pytest.raises(AssertionError, match="withdrawal"):
        V.visits("Cold", seed, starts, choice, errors)
    choice[-1, -1] ^= 1
    assert V.visits("Cold", seed, starts, choice, errors)[1] == pytest.approx(1-1/(3*7*1969))


def test_charts_read_controls_and_check_both_phase_orders(tmp_path, monkeypatch):
    control, out = tmp_path/"control", tmp_path/"out"
    control.mkdir()
    out.mkdir()
    monkeypatch.setattr(V.M, "schedule", lambda seed, steps: repeated(steps))
    groups = {"Warm": ["F"], "Cold": tuple("ABCDEF")}
    minima = {r: [1., 1.] for r in V.M.ENERGY_RULES}
    (out/"selection.json").write_text(json.dumps({"warm": ["F"], "minima": minima}))
    for path in (control, out):
        data = dict(ticks=[8, 16, 32], scores={}, phases={})
        for start, rules in groups.items():
            for rule in (("Known", "Auto") if path == control else rules):
                for seed in (1, 2):
                    run = f"{start}{rule}_s{seed}"
                    base = (.3 if path == control else .1)*seed
                    def targets(v):
                        return dict(court=dict(ball=[0, v, 1]), discs=dict(food=[0, v/2, 1]))
                    data["scores"][run] = {str(t): targets(base+i/100)
                                            for i, t in enumerate(V.M.checkpoints(start))}
                    data["phases"][run] = dict(court=targets(base+(1+seed)/100),
                                                discs=targets(base+(4-seed)/100))
                    if rule == "Known":
                        continue
                    folder = path/run
                    folder.mkdir()
                    starts = repeated(V.M.CYCLES[start][-1])
                    choice = V.M.labels(seed, starts)
                    errors = np.stack((choice, 1-choice), axis=-1)
                    np.savez_compressed(folder/"events.npz", starts=starts, choice=choice, error=errors)
        (path/"skills.json").write_text(json.dumps(data))

    scores = V.accuracies(out, control, groups)
    assert scores["Warm", "F", 2, "court", "discs"] == pytest.approx(.22)
    assert scores["Cold", "B", 1, "court", "discs"] == pytest.approx(.13)
    assert scores["Cold", "Auto", 2, "discs", "final"] == pytest.approx(.325)
    images = out/"images"
    V.render(out, None, None, control, images, charts_only=True)
    assert not (out/"videos").exists()
    for name in ("assignments", "forecasts"):
        path = images/f"{name}.png"
        with Image.open(path) as chart:
            assert chart.width == 960 and path.stat().st_size <= 200_000
    data["scores"]["ColdF_s1"]["60000"]["court"]["ball"][1] = .8
    (out/"skills.json").write_text(json.dumps(data))
    with pytest.raises(AssertionError):
        V.accuracies(out, control, groups)


def test_scene_uses_true_order_and_final_percentages(monkeypatch):
    labels = []
    text = V.ImageDraw.ImageDraw.text

    def capture(draw, xy, label, **kwargs):
        labels.append(label)
        return text(draw, xy, label, **kwargs)

    monkeypatch.setattr(V.ImageDraw.ImageDraw, "text", capture)
    truth = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None, None], (1, 256, 64, 64))
    exam = SimpleNamespace(kind="breakout", S=64, frames=truth, state={"live": np.zeros((1, 256), bool)})
    forecasts = [SimpleNamespace(choice=i % 2, frames=truth[0, j:j+32]) for i, j in enumerate((1, 41, 81))]
    frames = V.scene("Cold", "court", exam, 0, 200, "D", forecasts, [.22, .01, .121])
    for frame, h in zip(frames, V.TIMELINE, strict=True):
        assert frame.shape == (720, 1280, 3)
        expected = [200+h, h, 40+h, 80+h] if h else [200]*4
        np.testing.assert_array_equal(frame[300, [42, 357, 672, 987], 0], expected)
    assert {"World label    /    Half A", "Raw error    /    Half B", "Raw error    /    Half A"} <= set(labels)
    assert {"22.00%", "1.00%", "12.10%"} <= set(labels)
    assert V.EXAMPLES*4*len(V.TIMELINE)/V.FPS == 64


def test_movie_uses_selected_rule_both_starts_and_matched_controls(monkeypatch):
    exam = SimpleNamespace(seed=1001, regular=lambda: (np.zeros(4, int), [200, 325, 450, 575]))
    marks = {d: {"work": "hash"} for d in V.ROUTES}
    monkeypatch.setattr(V.E, "exam_for", lambda env, name: exam)
    monkeypatch.setattr(V.E, "fingerprint", lambda exam: "hash")
    monkeypatch.setattr(V, "replay", lambda root, run, *args: [(root, run)]*4)
    monkeypatch.setattr(V, "scene", lambda *args: [args])
    scores = {(start, r, 1, d, "final"): i/10 for start in ("Cold", "Warm") for d in V.ROUTES
              for i, r in enumerate(("Known", "Auto", "D"), 1)}
    scenes = list(V.movie("here", "previous", marks, "D", scores))
    assert scenes == [(s, d, exam, 0, tick, "D", [("previous", f"{s}Known_s1"), ("previous", f"{s}Auto_s1"),
                                                 ("here", f"{s}D_s1")], [.1, .2, .3])
                      for d in ("court", "discs") for s in ("Cold", "Warm") for tick in (200, 325, 450, 575)]

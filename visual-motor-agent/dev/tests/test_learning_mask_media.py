"""Task 00216. Count visits from training events and verify the movie's source rows."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import learning_mask_media as M


def test_percentages_do_not_round_away_replay_exceptions():
    assert [M.percentage(s) for s in (0, 1/42000, 41999/42000, 1)] == [
        "0.00%", "<0.01%", ">99.99%", "100.00%"]


@pytest.mark.parametrize("seed", [1, 2])
def test_newest_visits_and_replayed_sources_exclude_mixed_windows(seed):
    n = 16000-31
    origins = np.zeros((n, 8), dtype=np.int64)
    origins[:, 0] = np.arange(n)
    origins[2000:, 4:7] = 2000   # The second world, repeated three times.
    origins[2000:, 7] = 1969     # Ends on the switch and must never count.
    choices = np.zeros_like(origins, dtype=np.int8)
    choices[:, 0] = (origins[:, 0]+31) // 2000 % 2
    choices[(origins[:, 0]+31) % 2000 < 31, 0] ^= 1
    choices[4000, 0] = 1         # First pure window on the second visit to the first world.
    choices[-12000:, 1:4] = [1, 0, 1]
    choices[-12000:, 4:7] = [0, 1, 0]
    rows = M.shares(origins, choices, seed)
    first, second = ("court", "discs") if seed == 1 else ("discs", "court")
    np.testing.assert_allclose(rows[first][0], [1, 1968/1969, 1, 1])
    np.testing.assert_allclose(rows[first][1:], [1-1/(1969*3), 1/3])
    np.testing.assert_array_equal(rows[second][0], np.zeros(4))
    np.testing.assert_allclose(rows[second][1:], [0, 2/3])


def skills():
    previous = {s: dict(court=dict(ball=[1, .8, 0]), discs=dict(food=[1, .4, 0])) for s in ("1", "2")}
    data = dict(ticks=[8, 16, 32], scores={}, decisions=[], previous=previous)
    for run in M.M.RUNS:
        start, rule, seed = M.M.spec(run)
        data["scores"][run] = {}
        for i, t in enumerate(M.M.checkpoints(start)):
            value = (10*seed + i*4 + (rule == "Known") + 5*(start == "Cold"))/100
            data["scores"][run][str(t)] = dict(court=dict(ball=[1, value, 0]), discs=dict(food=[1, value/2, 0]))
        if rule == "Auto":
            for j, last in enumerate(("court", "discs")):
                for domain, scale in [("court", 100), ("discs", 200)]:
                    v = 10*seed + (2 + (j ^ (seed-1)))*4 + 5*(start == "Cold")
                    data["decisions"].append(dict(start=start, seed=seed, last=last, domain=domain,
                                                  known=(v+1)/scale, auto=v/scale, previous=80/scale, floor=20/scale))
    return data


def test_phase_means_match_the_decisions_for_both_orders():
    data = skills()
    rows = M.phase_means(data)
    assert rows["Warm", 1, "court", "court", "Auto"] == pytest.approx(.18)
    assert rows["Warm", 2, "court", "court", "Known"] == pytest.approx(.33)
    assert rows["Cold", 2, "discs", "discs", "Auto"] == pytest.approx(.165)
    assert rows["Warm", 1, "discs", "court", "Reference"] == .8
    assert rows["Cold", 1, "discs", "discs", "Reference"] == .1
    data["scores"]["ColdAuto_s2"]["46000"]["discs"]["food"][1] = .99
    with pytest.raises(AssertionError):
        M.phase_means(data)


def test_charts_only_read_local_pure_assignments_and_selected_scores(tmp_path, monkeypatch):
    (tmp_path / "skills.json").write_text(json.dumps(skills()))
    # Replaying only the newest window in this fixture keeps both worlds equally represented.
    def schedule(seed, steps):
        return np.broadcast_to(np.arange(steps-31)[:, None], (steps-31, 8))

    monkeypatch.setattr(M.M, "schedule", schedule)
    for run in M.M.RUNS:
        start, rule, seed = M.M.spec(run)
        if rule == "Auto":
            (tmp_path / run).mkdir()
            origins = schedule(seed, M.M.CYCLES[start][-1])
            choice = M.M.labels(seed, origins) if start == "Warm" else np.full(origins.shape, seed-1, np.int8)
            error = np.stack((choice, 1-choice), axis=-1).astype(np.int64)
            np.savez_compressed(tmp_path / run / "events.npz", starts=origins, choice=choice, error=error)
    images = tmp_path / "images"
    M.render(tmp_path, None, None, images, charts_only=True)
    assert not (tmp_path / "videos").exists()
    for chart in ("assignments", "forecasts"):
        path = images / (chart + ".png")
        with Image.open(path) as im:
            assert im.width == 960 and path.stat().st_size <= 200_000
            if chart == "assignments":
                pixels = np.asarray(im.convert("RGB"))
                for i, expect in enumerate(([True, False, True, False], [True, True, False, False])):
                    rows = pixels[185 + 229*i + np.arange(4)*38, 190]
                    np.testing.assert_array_equal(rows[:, 2] > rows[:, 0], expect)


def fake_exam():
    e = np.repeat(np.arange(16), 16)
    s = np.tile(np.arange(200, 2076, 125), 16)
    return SimpleNamespace(kind="breakout", S=64, seed=1001, regular=lambda: (e, s),
                           frames=np.broadcast_to(np.uint8(0), (16, 2300, 64, 64)),
                           state={"live": np.zeros((16, 2300), bool)})


def test_replay_checks_archived_masks_and_selected_forecasts(tmp_path, monkeypatch):
    exam = fake_exam()
    e, s = exam.regular()
    errors = np.tile([[2, 1], [0, 2], [0, 0], [5, 2]], (64, 1))
    closed = []
    corrupt = []

    def load(out, run, step, domain, name, marks):
        assert name == "work" and step == 60000 and run in ("ColdKnown_s1", "ColdAuto_s1")
        choice = errors.argmin(1) if run == "ColdAuto_s1" else np.full(256, int(domain == "discs"))
        raw = {}
        for key, routes in (("court", np.zeros(256)), ("discs", np.ones(256)), ("selected", choice)):
            sq = np.repeat((routes[:, None]+1)**2 * 4096, 3, axis=1)
            raw[key] = dict(e=e, s=s, ticks=[8, 16, 32], sq=sq)
        for key in corrupt:
            raw[key]["sq"][3, 1] += 1
        return raw, choice, errors

    def adapter(out, run, step, route):
        assert out == tmp_path and step == 60000
        return SimpleNamespace(value=1+(route == "discs"), close=lambda: closed.append(route))

    def dreams(model, recording, copies, ticks, horizon, warm):
        assert recording is exam and horizon == 32 and warm == 64
        np.testing.assert_array_equal([copies, ticks], [e[:64], s[:64]])
        return np.broadcast_to(np.uint8(model.value), (64, 32, 64, 64)), None

    monkeypatch.setattr(M.L, "adapter", adapter)
    monkeypatch.setattr(M.L, "load", load)
    monkeypatch.setattr(M.E.W, "dreams", dreams)
    known = M.replay(tmp_path, "ColdKnown_s1", "court", exam, {})
    auto = M.replay(tmp_path, "ColdAuto_s1", "court", exam, {})
    assert closed == ["court", "discs"]*2
    assert [x.choice for x in known] == [0]*4
    assert [x.choice for x in auto] == [1, 0, 0, 1]
    assert [x.frames[0, 0, 0] for x in auto] == [2, 1, 1, 2]
    for key in ("court", "discs", "selected"):
        corrupt[:] = [key]
        with pytest.raises(AssertionError):
            M.replay(tmp_path, "ColdAuto_s1", "court", exam, {})


def test_movie_sources_and_timing(monkeypatch):
    exam = fake_exam()
    marks = {d: {"work": "ok"} for d in M.ROUTES}
    monkeypatch.setattr(M.E, "exam_for", lambda env, name: exam)
    monkeypatch.setattr(M.E, "fingerprint", lambda exam: "ok")
    monkeypatch.setattr(M, "replay", lambda out, run, d, exam, marks: [run]*4)
    monkeypatch.setattr(M, "scene", lambda *args: [args])
    assert list(M.movie(None, marks)) == [
        (start, domain, exam, 0, tick, f"{start}Known_s1", f"{start}Auto_s1")
        for domain in ("court", "discs") for start in ("Warm", "Cold") for tick in (200, 325, 450, 575)]
    assert len(M.TIMELINE)*16/M.FPS == 64
    marks["court"]["work"] = "wrong"
    with pytest.raises(ValueError, match="recording"):
        next(M.movie(None, marks))


def test_scene_labels_and_panels_follow_actual_choices(monkeypatch):
    calls = []
    text = M.ImageDraw.ImageDraw.text

    def capture(draw, xy, label, **kwargs):
        calls.append(label)
        return text(draw, xy, label, **kwargs)

    monkeypatch.setattr(M.ImageDraw.ImageDraw, "text", capture)
    truth = np.broadcast_to(np.arange(256, dtype=np.uint8)[None, :, None, None], (1, 256, 64, 64))
    exam = fake_exam()
    exam.frames = truth
    known = M.Forecast(truth[0, 1:33], 0, np.array([1, 0]))
    auto = M.Forecast(truth[0, 61:93], 1, np.array([2, 1]))
    film = M.scene("Cold", "court", exam, 0, 200, known, auto)
    ticks = [0]*6 + list(range(1, 17)) + [16]*6 + list(range(17, 33)) + [32]*4
    for frame, h in zip(film, ticks, strict=True):
        assert frame.shape == (720, 1280, 3)
        np.testing.assert_array_equal(frame[300, [50, 458, 866], 0], [200+h, h, 60+h] if h else [200]*3)
    assert "Known    /    Supplied half A" in calls
    assert "Auto    /    Selected half B" in calls
    assert any("A   2    /    B   1" in label for label in calls)
    assert all("Discs" not in caption for caption in calls)

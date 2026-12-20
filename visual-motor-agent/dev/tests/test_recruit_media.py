"""Task 00219. Pure visits, scoring checkpoints and replayed selector choices on synthetic data."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import recruit_media as M
from recruit_media import P


@pytest.fixture
def short(monkeypatch):
    # One pure row per visit, but keep 16 Orbit visits including two without guarantees.
    for k, v in dict(BLOCK=32, BRANCH=64, INTRO=128, END=1664, WITHDRAW=1472).items():
        monkeypatch.setattr(P, k, v)


def archive(seed):
    starts = np.repeat(np.arange(P.BRANCH-31, P.END-31)[:, None], 8, axis=1)
    source = P.labels(starts, seed, False)
    return dict(starts=starts, choice=source, error=1-np.eye(3, dtype=np.int64)[source])


@pytest.mark.parametrize("seed", [1, 2])
def test_winners_and_learning_count_pure_visits_and_replay_sources(short, seed):
    a = archive(seed)
    start = P.INTRO-P.BRANCH
    # On the first Orbit visit, a wins the final (pure) row but c receives it.
    a["error"][start:start+32, 0] = (0, 1, 2)
    a["error"][start+32:start+63, 0] = (2, 1, 0)  # Mixed next visit.
    tail = slice(P.WITHDRAW-P.BRANCH, None)
    a["starts"][tail, 1:] = [0, 0, 32, 128, 128, 128, 97]  # Mixed last window must be excluded.
    a["choice"][tail, 1:] = [seed-1, 2, 2-seed, 2, 2, 1, 0]
    a["error"][tail, 1:] = 1-np.eye(3, dtype=np.int64)[a["choice"][tail, 1:]]
    shares = M.shares(a, seed, "Hunger")
    raw, trained, fresh, replay = shares["orbit"]
    assert raw.shape == trained.shape == (16, 3)
    np.testing.assert_array_equal(raw[0], [1, 0, 0])
    np.testing.assert_array_equal(raw[1:], trained[1:])
    np.testing.assert_array_equal(trained[:, 2], np.ones(16))
    assert (fresh, replay) == (1, 2/3)
    assert shares[P.ROUTES[seed-1]][2:] == (1, .5)
    assert shares[P.ROUTES[2-seed]][2:] == (1, 1)
    with pytest.raises(AssertionError):
        M.shares(a, seed, "Plain")
    a["error"][-1, 0] = [2, 1, 0]
    with pytest.raises(AssertionError):
        M.shares(a, seed, "Hunger")


def skills():
    data = {}
    for run, (rule, seed) in P.SPECS.items():
        data[run] = {}
        for k, t in enumerate(M.F.steps(run)):
            value = (20*seed + 2*k + (rule == "Hunger"))/100
            data[run][str(t)] = dict(court=dict(ball=[1, value, 0]), discs=dict(food=[1, value/2, 0]),
                                    orbit=dict(square=[1, value/4, 0]))
    return dict(scores=data, ticks=[8, 16, 32])


def test_charts_read_only_events_and_scores(tmp_path, short, monkeypatch):
    # P.BRANCH changed in the short event fixture. Redirect only the score key.
    data = skills()
    for seed in (1, 2):
        base = data["scores"][f"Base_s{seed}"]
        base[str(P.BRANCH)] = base.pop("240000")
        a = archive(seed)
        for rule in M.RULES:
            folder = tmp_path / f"{rule}_s{seed}"
            folder.mkdir()
            np.savez(folder / "events.npz", **a)
    (tmp_path / "skills.json").write_text(json.dumps(data))
    rows = M.scores(data)
    assert rows["orbit", 1, "Hunger"][0] == .05
    assert rows["court", 2, "Hunger"][-1] == .55
    assert rows["discs", 2, "Plain"][-2:].mean() == pytest.approx(.265)
    monkeypatch.setattr(M.F, "marks", lambda *_: pytest.fail("Asked for recordings"))
    M.render(tmp_path, None, tmp_path / "images", charts_only=True)
    for png in ("assignments.png", "forecasts.png"):
        path = tmp_path / "images" / png
        assert path.stat().st_size <= 200*1024
        with Image.open(path) as im:
            assert im.width == 960


def exam():
    return SimpleNamespace(seed=1001, frames=np.zeros((1, 256, 64, 64), np.uint8),
                           centres=np.full((1, 256, 2), [12, 25]),
                           regular=lambda: (np.zeros(64, int), 100+np.arange(64)))


@pytest.mark.parametrize("rule", M.RULES)
def test_movie_uses_scored_path_and_checks_each_archive(monkeypatch, rule):
    paths = {name: dict(sq=np.full((64, 3), (i+1)**2 * 64**2)) for i, name in enumerate(P.ROUTES)}
    choice = np.arange(64) % 3
    expected = np.full(64, 2) if rule == "Known" else choice
    paths["selected"] = dict(sq=np.repeat(((expected+1)**2 * 64**2)[:, None], 3, axis=1))
    monkeypatch.setattr(M.F, "load", lambda *_: (paths, choice, 1-np.eye(3)[choice]))
    monkeypatch.setattr(M.F, "adapter", lambda *a: SimpleNamespace(route=a[-1], close=lambda: None))

    def dreams(model, exam, e, s, length, warm):
        assert len(e) == len(s) == 64 and length == 32 and warm == 64
        return np.full((64, length, 64, 64), P.ROUTES.index(model.route)+1, np.uint8), None

    monkeypatch.setattr(M.E.W, "dreams", dreams)
    args = (None, rule+"_s1", "orbit", exam(), {})
    result = M.replay(*args)
    assert len(result) == 4
    for i, prediction in enumerate(result):
        assert prediction.choice == expected[i]
        assert (prediction.frames == expected[i]+1).all()
    paths["court"]["sq"][-1, -1] += 1
    with pytest.raises(AssertionError):
        M.replay(*args)
    paths["court"]["sq"][-1, -1] -= 1
    paths["selected"]["sq"][2, 1] += 1
    with pytest.raises(AssertionError):
        M.replay(*args)


def test_movie_orders_and_outlines(monkeypatch):
    fake = exam()
    marks = {domain: {"work": "abc"} for domain in P.ROUTES}
    monkeypatch.setattr(M.F, "exam_for", lambda *_: fake)
    monkeypatch.setattr(M.E, "fingerprint", lambda _: "abc")
    paths = [M.Forecast(np.zeros((32, 64, 64), np.uint8), j, np.zeros(3)) for j in range(3)]
    frames = M.scene("orbit", fake, 0, 100, paths, [.1, .2, .3])
    first = next(frames)
    assert first.shape == (720, 1280, 3)
    for _ in range(6):
        frame = next(frames)
    y, x = 248+21*4, 8*4
    assert tuple(frame[y, 40+x]) == tuple(first[y, 355+x]) == (0, 0, 0)
    for left in (355, 670, 985):
        assert tuple(frame[y, left+x]) == M.V.RIM["ball"]
        assert tuple(frame[y+35, left+x+35]) == M.V.RIM["ball"]

    monkeypatch.setattr(M, "replay", lambda out, run, *_: [run]*4)

    def scene(domain, exam, copy, tick, runs, rates):
        assert runs == ["Known_s1", "Plain_s1", "Hunger_s1"]
        yield domain, copy, tick

    monkeypatch.setattr(M, "scene", scene)
    actual = list(M.movie(None, marks, M.scores(skills())))
    assert actual == [(world, 0, i) for world in P.ROUTES for i in range(100, 104)]
    assert len(actual)*len(M.TIMELINE)/M.FPS == 48

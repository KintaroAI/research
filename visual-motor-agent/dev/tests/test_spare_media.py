"""Task 00220. Novel can override only the newest example before withdrawal."""
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
import spare_media as S
from spare_media import F, M, P


@pytest.fixture
def short(monkeypatch):
    # A 32-tick visit has a single pure newest row. Keep the two lead-in
    # visits, 14 cycles with intervention and two cycles after withdrawal.
    for module in (P, M.P):
        for k, v in dict(BLOCK=32, INTRO=240064, WITHDRAW=241408, END=241600).items():
            monkeypatch.setattr(module, k, v)


def archive(seed, rule):
    starts = np.repeat(np.arange(P.BRANCH-31, P.END-31)[:, None], 8, axis=1)
    n = len(starts)
    labels = P.labels(starts, seed, False)
    raw = labels.copy()
    action = np.zeros(n, np.uint8)
    opened = np.zeros(n, bool)
    surprise = np.zeros(n, bool)
    if rule == "Novel":
        # First pure Orbit row and first pure old-world row. The other
        # surprising rows are in the lead-in, at a switch or after withdrawal.
        surprise[[31, 95, 96, 127, 191, -1]] = True
        opened[[95, 191]] = True
        raw[[95, 96, 127], 0] = 0
        action[[95, 96, 127]] = 1
        action[191] = 2
    choice = raw.copy()
    choice[action == 1, 0] = 2
    return dict(starts=starts, error=1-np.eye(3, dtype=np.int64)[raw], choice=choice,
                action=action, opportunity=opened, surprise=surprise)


@pytest.mark.parametrize("seed", [1, 2])
def test_novel_overrides_and_early_pure_rows(short, seed):
    events = archive(seed, "Novel")
    got = S.triggers(events, seed)
    assert got["orbit"] == (2/14, 2, 1)
    assert got[P.ROUTES[seed-1]] == (1/14, 0, 1)
    assert got[P.ROUTES[2-seed]] == (0, 0, 0)
    raw, trained, fresh, replay = M.shares(events, seed, "Novel")["orbit"]
    np.testing.assert_array_equal(raw[0], [1, 0, 0])
    np.testing.assert_array_equal(trained[0], [0, 0, 1])
    assert fresh == replay == 1
    with pytest.raises(AssertionError):
        M.shares(events, seed, "Plain")
    events["action"][-1] = 1
    with pytest.raises(ValueError, match="intervention"):
        S.triggers(events, seed)
    events["action"][-1] = 0
    events["choice"][-1, 0] = 2
    with pytest.raises(AssertionError):
        M.shares(events, seed, "Novel")
    events["action"][191] = 1
    with pytest.raises(ValueError, match="natural"):
        S.triggers(events, seed)


def skills():
    scores = {}
    for run, (rule, seed) in P.SPECS.items():
        scores[run] = {}
        for j, step in enumerate(F.steps(run)):
            value = (.2*seed + j/100 + .1*(rule == "Novel"))
            scores[run][str(step)] = {d: {F.KINDS[d][0]: [1, value, 0]} for d in P.ROUTES}
    return dict(scores=scores, ticks=F.TICKS)


def test_charts_only_use_local_events_and_scores(short, tmp_path, monkeypatch):
    for rule in P.RULES:
        for seed in (1, 2):
            folder = tmp_path / f"{rule}_s{seed}"
            folder.mkdir()
            np.savez(folder / "events.npz", **archive(seed, rule))
    (tmp_path / "skills.json").write_text(json.dumps(skills()))
    monkeypatch.setattr(F, "marks", lambda *_: pytest.fail("Opened a recording"))
    S.render(tmp_path, None, tmp_path / "images", charts_only=True)
    assert "14.29% surprise, 2 starts, 1 forced" in S.descriptions(tmp_path)["orbit"]
    for file in ("forecasts.png", "assignments.png"):
        path = tmp_path / "images" / file
        assert path.stat().st_size <= 200*1024
        with Image.open(path) as im:
            assert im.width == 960


def test_spare_movie_uses_spare_paths_and_seed_one(monkeypatch):
    fake = SimpleNamespace(seed=1001, frames=np.zeros((1, 256, 64, 64), np.uint8),
                           regular=lambda: (np.zeros(64, int), 100+np.arange(64)))
    marks = {domain: {"work": "abc"} for domain in P.ROUTES}
    monkeypatch.setattr(F, "exam_for", lambda *_: fake)
    monkeypatch.setattr(M.E, "fingerprint", lambda _: "abc")
    monkeypatch.setattr(M.F, "adapter", lambda *_: pytest.fail("Loaded a vm-00204 checkpoint"))
    monkeypatch.setattr(F, "adapter", lambda *a: SimpleNamespace(route=a[-1], close=lambda: None))

    def load(out, run, step, domain, name, fingerprints):
        rule, seed = P.SPECS[run]
        assert seed == 1 and step == 340000 and name == "work" and fingerprints == marks
        raw = {d: dict(sq=np.full((64, 3), (i+1)**2 * 64**2)) for i, d in enumerate(P.ROUTES)}
        winner = 2 if rule == "Novel" else 0
        raw["selected"] = raw[domain if rule == "Known" else P.ROUTES[winner]]
        choice = np.full(64, winner, np.int8)
        return raw, choice, 1-np.eye(3)[choice]

    def dreams(model, exam, e, s, length, warm):
        frame = np.uint8(P.ROUTES.index(model.route)+1)
        return np.broadcast_to(frame, (64, 32, 64, 64)), None

    def scene(domain, exam, copy, tick, paths, rates, rules, context):
        assert rules == ("Known", "Plain", "Novel")
        assert "spare C" in context and "Novel" in context
        assert [p.choice for p in paths] == [P.ROUTES.index(domain), 0, 2]
        np.testing.assert_allclose(rates, [.27, .27, .37])
        yield domain, copy, tick

    monkeypatch.setattr(F, "load", load)
    monkeypatch.setattr(M.E.W, "dreams", dreams)
    monkeypatch.setattr(M, "scene", scene)
    records = list(S.movie(None, marks, M.scores(skills(), P.RULES)))
    assert records == [(d, 0, tick) for d in P.ROUTES for tick in range(100, 104)]
    assert len(records)*len(M.TIMELINE)/M.FPS == 48

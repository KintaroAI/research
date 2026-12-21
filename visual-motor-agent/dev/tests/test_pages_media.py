"""Task 00235. Correct tick, challenger, and checkpoint labels across three worlds."""
import numpy as np
from PIL import ImageColor
import pytest

import pages_media as M


def events(path):
    offsets = np.array([[0], [500]])
    starts = (offsets+np.arange(469)).ravel()
    origin = (offsets+np.arange(23, 488, 16)).ravel()[1:]
    ids = np.tile(np.uint8([7, 8, 9, 11]), (59, 1))
    # The outsider is better than the previous best at the first verdict after the cut.
    ids[30:] = [11, 8, 9, 0]
    errors = np.tile(np.float32([.1, .2, .3, .25]), (59, 1))
    errors[29, 3] = .05
    after = np.vstack((ids[1:, :3], ids[-1, :3]))
    swap = np.full(59, -1, np.int8)
    swap[29] = 0
    teams = np.tile(np.uint8([7, 8, 9]), (938, 1))
    teams[470:] = [11, 8, 9]
    np.savez(path / "training_1000.npz", starts=starts, ids=teams)
    np.savez(path / "contests_1000.npz", origin=origin, ids=ids, errors=errors, after=after, swap=swap)
    return starts, teams


def test_roles_are_carried_across_cut_and_change_after_learning(tmp_path):
    starts, teams = events(tmp_path)
    trace = M.trace(tmp_path, 1000)
    assert (trace.roles[:31] == -1).all()
    assert (trace.roles[500:523] == [7, 8, 9, -1]).all()
    assert (trace.roles[523:532] == [7, 8, 9, 11]).all()
    assert trace.roles[532].tolist() == [11, 8, 9, -1]
    assert (trace.verdict[29], trace.winner[29], trace.replaced[29]) == (531, 7, 7)
    teams[469] = teams[470]
    np.savez(tmp_path / "training_1000.npz", starts=starts, ids=teams)
    with pytest.raises(AssertionError):
        M.trace(tmp_path, 1000)


def test_world_switch_uses_last_and_first_real_pixels(monkeypatch):
    def stream(*args):
        for i, domain in enumerate(M.T.schedule(1)):
            values = ((np.arange(500)+500*i)%256).astype(np.uint8)
            yield domain, np.broadcast_to(values[:, None, None], (500, 64, 64))

    monkeypatch.setattr(M.T, "stream", stream)
    cases = list(M.windows(None, None))
    assert [(t, old, new) for t, old, new, _ in cases] == [
        (176000, "court", "discs"), (178000, "discs", "text"),
        (180000, "text", "court"), (240000, "discs", "text")]
    for cut, _, _, frames in cases:
        np.testing.assert_array_equal(frames[:, 0, 0], np.arange(cut-96, cut+96)%256)


def test_lamps_and_timeline_show_current_members(tmp_path, monkeypatch):
    events(tmp_path)
    trace = M.trace(tmp_path, 1000)
    monkeypatch.setattr(M, "CUTS", (500,))
    values = np.arange(192, dtype=np.uint8)
    frames = np.broadcast_to(values[:, None, None], (192, 64, 64))
    rows = np.arange(20)
    for i, frame in enumerate(M.dashboard(trace, 500, "discs", "text", frames)):
        if i not in (95, 96, 119, 127, 128):
            continue
        assert frame[210, 200, 1] == i
        lights = frame[172+62*(rows//5), M.LIGHTS+9+62*(rows%5)]
        expected = np.tile(ImageColor.getrgb(M.CARD), (20, 1))
        for code, color in zip(trace.roles[404+i], M.COLORS):
            if code >= 0:
                expected[code] = ImageColor.getrgb(color)
                np.testing.assert_array_equal(frame[555+11*int(code), M.LEFT+i*M.STEP+3], expected[code])
        np.testing.assert_array_equal(lights, expected)


def test_text_example_order_and_registered_horizon_labels():
    a = dict(ids=[1, 3, 5], episodes=np.zeros((1, 16), int), origins=np.arange(23, 39)[None],
             model=np.full((1, 16, 6), M.text.BLANK), truth=np.full((1, 16, 6), M.text.ALPHABET.index("F")),
             clear=np.zeros((1, 16, 6), bool), observed=np.zeros((1, 24, 64, 64), np.uint8),
             future=np.full((1, 32, 64, 64), 107, np.uint8), movie=np.full((1, 32, 64, 64), 73, np.uint8))
    assert M.examples("text", a) == [0, 8]
    data = [a]*3
    assert M.outcome("text", data, 0, 1, 1)[0] == "Blank    Miss"
    assert M.character(M.text.ALPHABET.index(" ")) == "Space"
    seq = M.scene("text", data, 0, 1)
    for i, frame in enumerate(seq):
        if i == 48:
            assert frame[200, 120, 0] == 107 and frame[200, 431, 0] == 73
            # +1 answer card visible immediately. The later outcomes are still hidden.
            assert frame[480:510, 350:610, 0].max() > 150
            assert frame[530:560, 350:610, 0].max() < 100
    assert i == 95


def four_events(path):
    """One replacement at tick 532 and one rank-only change at 548."""
    events(path)
    with np.load(path / "contests_1000.npz") as data:
        origin, errors, swap = (data[k] for k in ("origin", "errors", "swap"))
    ids = np.tile(np.uint8([0, 1, 3, 2]), (len(origin), 1))
    ids[30] = [2, 1, 3, 0]
    ids[31:] = [1, 2, 3, 0]
    errors[30, :2] = [.2, .1]
    after = np.vstack((ids[1:, :3], ids[-1, :3]))
    np.savez(path / "contests_1000.npz", origin=origin, errors=errors, swap=swap, ids=ids, after=after)
    with np.load(path / "training_1000.npz") as data:
        starts = data["starts"]
    teams = np.repeat(ids[0:1, :3], len(starts), axis=0)
    teams[470:486] = [2, 1, 3]
    teams[486:] = [1, 2, 3]
    np.savez(path / "training_1000.npz", starts=starts, ids=teams)
    (path / "info.json").write_text('{"bank":4}')


def test_size_validated_against_metadata_and_observed_ids(tmp_path):
    events(tmp_path)
    assert M.trace(tmp_path, 1000).size == 20
    with pytest.raises(ValueError, match="contest"):
        M.trace(tmp_path, 1000, size=4)
    four_events(tmp_path)
    assert M.trace(tmp_path, 1000).size == 4
    with pytest.raises(ValueError, match="bank size"):
        M.trace(tmp_path, 1000, size=20)


def test_four_model_lamps_and_replacement_markers(tmp_path, monkeypatch):
    four_events(tmp_path)
    row = M.trace(tmp_path, 1000, size=4)
    monkeypatch.setattr(M, "CUTS", (500,))
    frames = np.zeros((192, 64, 64), np.uint8)
    states = {500: [0, 1, 3, -1], 523: [0, 1, 3, 2], 531: [0, 1, 3, 2],
              532: [2, 1, 3, -1], 548: [1, 2, 3, -1], 595: [1, 2, 3, 0]}
    for t, image in enumerate(M.dashboard(row, 500, "court", "text", frames), 404):
        if t not in states:
            continue
        expected = np.tile(ImageColor.getrgb(M.CARD), (4, 1))
        for code, color in zip(states[t], M.COLORS):
            if code >= 0:
                expected[code] = ImageColor.getrgb(color)
                assert tuple(image[570+53*code, M.LEFT+6*(t-404)+3]) == ImageColor.getrgb(color)
        np.testing.assert_array_equal(image[180, M.LIGHTS+134*np.arange(4)+12], expected)
        # A change of rank can change a lamp color without changing membership.
        for marker in (532, 548):
            dot = image[764, M.LEFT+6*(marker-404)+3]
            assert (tuple(dot) == ImageColor.getrgb(M.INK)) == (marker == 532 and t >= 532)

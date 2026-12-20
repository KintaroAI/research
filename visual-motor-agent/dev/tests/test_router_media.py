"""Tasks 00230–00231. Both gate displays and the 60k continuation boundary."""
import numpy as np
from PIL import ImageColor
import pytest

import router_media as R


def trace(pair):
    ids = np.full((500, 2), -1, np.int8)
    ids[23] = pair
    ids[24:] = pair[::-1]
    gains = np.zeros_like(ids, np.float32)
    gains[23:] = [.7, .3]
    return ids, gains


def test_sources_and_matching_inputs(tmp_path):
    learned, frozen = tmp_path / "learned", tmp_path / "frozen"
    learned.mkdir()
    frozen.mkdir()
    early, roots = R.sources(frozen, learned, None, 60000)
    assert roots == dict(Random=frozen, Twenty=learned, Solo=learned)
    frames = np.zeros((500, 64, 64), np.uint8)
    for i, root in enumerate((frozen, learned)):
        ids, gains = trace([i, i+1])
        np.savez(root / "switch.npz", frames=frames, ids=ids, gains=gains)
    _, pairs = R.histories(roots, "switch", 60000)
    assert [p[0][23, 0] for p in pairs] == [0, 1]
    with pytest.raises(ValueError, match="--random"):
        R.sources(tmp_path, learned, None, 480000)
    prefix, suffix = R.sources(tmp_path, learned, frozen, 480000)
    assert prefix == early and set(suffix.values()) == {tmp_path}
    for arm in R.BANKS:
        frames[100, 5, 1] += 1
        np.savez(tmp_path / f"{arm}_switch.npz", frames=frames, ids=ids, gains=gains)
    with pytest.raises(AssertionError):
        R.histories(suffix, "switch", 480000)


def test_both_banks_and_live_history_columns_match_input():
    frames = np.broadcast_to(np.arange(500).astype(np.uint8)[:, None, None], (500, 64, 64))
    routes = trace([3, 17]), trace([6, 12])
    rows = np.arange(20)
    for t, frame in enumerate(R.dashboard("switch", frames, routes, 60000)):
        assert frame[200, 180, 2] == t
        for x, (ids, gains) in zip(R.COLUMNS, routes):
            lights = frame[177+62*(rows//5), x+9+62*(rows%5)]
            expected = np.tile(ImageColor.getrgb(R.CARD), (20, 1))
            if t >= 23:
                for j, color in zip(ids[t], R.COLORS):
                    expected[j] = ImageColor.getrgb(color)
                    np.testing.assert_array_equal(frame[650+13*int(j), x+t], expected[j])
                cut = x+330+round(float(gains[t, 0])*156)
                np.testing.assert_array_equal(frame[360, cut-1], expected[ids[t, 0]])
                np.testing.assert_array_equal(frame[360, cut], expected[ids[t, 1]])
            np.testing.assert_array_equal(lights, expected)
        if t == 25:
            break
    routes[1][0][2] = 0
    with pytest.raises(ValueError, match="warm-up"):
        next(R.dashboard("switch", frames, routes, 480000))


def test_usage_includes_prefix_exactly_once(tmp_path):
    short, long = tmp_path / "short", tmp_path / "long"
    for i, root in enumerate((short, long)):
        folder = root / "Random_s2"
        folder.mkdir(parents=True)
        starts = np.arange(0, 60000) if i == 0 else np.arange(60000, 480000)
        starts = starts[starts % 500 <= 468]
        ids = np.tile([0, i+1], (len(starts), 1)).astype(np.uint8)
        np.savez(folder / "training.npz", ids=ids, starts=starts)
    bins = R.activity({"Random": short}, {"Random": long}, "Random", 2, 480000)
    assert bins.shape == (20, 120)
    assert (bins[0] == 1).all() and (bins[1, :15] == 1).all() and (bins[2, 15:] == 1).all()
    assert (bins[1, 15:] == 0).all() and (bins[2, :15] == 0).all()
    with pytest.raises(AssertionError):
        R.activity({"Random": short}, {"Random": short}, "Random", 2, 480000)

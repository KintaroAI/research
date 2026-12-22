import numpy as np
import pytest

import priming_data as P


def test_new_streams_do_not_open_exams_or_old_episodes(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("Only new source boards may supply training data")

    for mod, key in [(P.X, "exam"), (P.X, "grid"), (P.X, "frames"), (P.X.S, "episode"),
                     (P.X.S, "exam"), (P.cross_discs, "cases")]:
        monkeypatch.setattr(mod, key, blocked)
    for kind in P.COUNTS:
        a = next(P.train(kind))
        assert a.shape == (64, 32, 64, 64)
        assert a.dtype == np.uint8 and a.flags.c_contiguous
        np.testing.assert_array_equal(a, next(P.train(kind)), strict=True)
    with pytest.raises(ValueError):
        next(P.train("Discs"))


def test_fresh_permutations_and_all_phases(monkeypatch):
    # Check every example before rasterization without allocating 7 GB of pixels.
    monkeypatch.setattr(P.X, "render", lambda ids: ids)
    assert P.COUNTS == dict(A=12000, D=12000, O=6000, new=24000)
    a, d, new = [np.concatenate(list(P.train(k))) for k in ("A", "D", "new")]
    np.testing.assert_array_equal(a[:, 23], d[:, 23])
    successor = np.empty(16, dtype=np.uint8)
    successor[P.X.CYCLE] = np.roll(P.X.CYCLE, -1)
    for kind, data in zip(("A", "D", "new"), (a, d, new), strict=True):
        n = P.COUNTS[kind]
        assert data.shape == (n, 32, 16) and data.dtype == np.uint8
        assert np.all(np.sort(data[:, 23]) == np.arange(16))
        starts = np.arange(n)
        assert np.ptp(np.bincount(starts % 7)) == 1
        change = (starts[:, None] % 7 + np.arange(-22, 9)) % 7 == 0
        observed = data[:, :-1]
        moved = (np.roll(observed, 1, axis=2) if kind == "A" else successor[observed])
        expected = np.where(change[:, :, None], moved, observed)
        np.testing.assert_array_equal(data[:, 1:], expected)
        assert np.all(data[:, 30] != data[:, 23])


def test_order_same_suffix_different_targets(monkeypatch):
    monkeypatch.setattr(P.X, "render", lambda ids: ids)
    windows = list(P.train("O"))
    assert all(0 < len(x) <= 64 and len(x) % 2 == 0 for x in windows)
    history, future = P.test("O")
    for seq, count in [(np.concatenate(windows), 6000), (np.concatenate((history, future), 1), 512)]:
        assert seq.shape == (count, 32, 16)
        assert np.all(seq[:, 0] != seq[:, 4])
        assert np.any(np.diff(np.sort(seq[:, 0]), axis=1) == 0)
        assert np.all(seq[:, :24] == np.repeat(seq[:, :24:4], 4, axis=1))
        assert np.all(seq[:, 8] == seq[:, 12]) and np.all(seq[:, 16] == seq[:, 20])
        assert np.all(seq[:, 24:] == seq[:, :1])
        np.testing.assert_array_equal(seq[::2, :4], seq[1::2, 4:8])
        np.testing.assert_array_equal(seq[1::2, :4], seq[::2, 4:8])
        np.testing.assert_array_equal(seq[::2, 8:24], seq[1::2, 8:24])


def test_preserve_open_rows_and_discs(monkeypatch):
    monkeypatch.setattr(P.X, "render", lambda ids: ids)
    for rule in ("A", "D"):
        src = P.X.exam(rule)
        history, future = P.test(rule)
        np.testing.assert_array_equal(history, src["history"].reshape(896, 24, 16))
        np.testing.assert_array_equal(future, src["future"].reshape(896, 8, 16))
    pair = object(), object()
    monkeypatch.setattr(P.cross_discs, "cases", lambda: pair)
    assert P.test("Discs") == pair
    with pytest.raises(ValueError):
        P.test("new")


def test_orbits_and_collision_detection(monkeypatch):
    P.disjoint()
    u = np.arange(16, dtype=np.uint8)
    pages = np.stack([np.roll(P.X.substitute(u, offset), shift)
                      for offset in range(16) for shift in range(16)])
    assert len(np.unique(P._orbits(pages))) == 1
    u[1] = u[0]
    assert P._orbits(u[None])[0] != P._orbits(pages)[0]
    original = P._boards

    def collision(new):
        grids = original(new)
        grids[0] = np.roll(P.X.substitute(P.X.exam("A")["history"][0, 0, -1], 5), 11)
        return grids

    monkeypatch.setattr(P, "_boards", collision)
    with pytest.raises(ValueError, match="Overlapping"):
        P.disjoint()

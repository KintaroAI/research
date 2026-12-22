"""Task 00285. Source and presentation checks without training a predictor."""
from collections import Counter

import numpy as np
import pytest

import stream_data as S


def test_unannounced_visits_are_a_complete_permutation_of_whole_pairs():
    assert S.COUNTS == dict(A=1000, D=1000, O=1000, R=12000, N=24000, S=24000)
    assert tuple(S.COUNTS) == ("A", "D", "O", "R", "N", "S")
    visits, ids = S.schedule(), S.order()
    assert visits == S.schedule()
    np.testing.assert_array_equal(ids, S.order())
    np.testing.assert_array_equal(np.sort(ids), np.arange(63000, dtype=np.int64), strict=True)
    assert len(visits) == 42
    assert Counter(x["kind"] for x in visits) == dict(A=4, D=4, O=4, R=10, N=10, S=10)
    assert [(v["kind"], v["start"]) for v in visits[:5]] == [
        ("A", 0), ("R", 122), ("N", 632), ("D", 1258), ("S", 1426)]
    offset = 0
    for kind, n in S.COUNTS.items():
        sizes = [v["stop"]-v["start"] for v in visits if v["kind"] == kind]
        assert min(sizes) >= 32 and max(sizes) >= 2*min(sizes) and sum(sizes) == n
        assert any(s % 4 == 2 for s in sizes)
        parts = []
        for v in visits:
            if v["kind"] != kind:
                continue
            idx = ids[v["start"]:v["stop"]]-offset
            assert ((idx >= 0) & (idx < n)).all()
            if kind in ("R", "N", "S", "O"):
                assert (idx[::2] % 2 == 0).all()
                assert (idx[1::2] == idx[::2]+1).all()
            if kind in ("R", "N", "S"):
                assert set(idx//(n//4)) == {0, 1, 2, 3}
            parts.append(idx)
        assert not np.array_equal(np.concatenate(parts), np.arange(n))
        offset += n
    for previous, current in zip(visits, visits[1:]):
        assert previous["stop"] == current["start"] and current["start"] % 2 == 0
        assert previous["kind"] != current["kind"]
    assert visits[-1]["stop"] == 63000


def ids_only(monkeypatch):
    for module in (S, S.L, S.P.X):
        monkeypatch.setattr(module, "render", lambda ids: ids)


def test_fresh_short_streams_match_original_rules(monkeypatch):
    ids_only(monkeypatch)
    successor = np.empty(16, dtype=np.uint8)
    successor[S.P.X.CYCLE] = np.roll(S.P.X.CYCLE, -1)
    for kind in ("A", "D", "O"):
        data = np.concatenate(list(S.train(kind)))
        assert data.shape == (1000, 32, 16)
        if kind == "O":
            assert np.all(data[:, 0] != data[:, 4])
            np.testing.assert_array_equal(data[::2, :4], data[1::2, 4:8])
            np.testing.assert_array_equal(data[1::2, :4], data[::2, 4:8])
            np.testing.assert_array_equal(data[::2, 8:24], data[1::2, 8:24])
            assert np.all(data[:, 24:] == data[:, :1])
        else:
            assert np.all(np.sort(data[:, 23]) == np.arange(16))
            changes = (np.arange(1000)[:, None]+np.arange(-22, 9)) % 7 == 0
            prior = data[:, :-1]
            nxt = np.roll(prior, 1, axis=2) if kind == "A" else successor[prior]
            np.testing.assert_array_equal(data[:, 1:], np.where(changes[..., None], nxt, prior))


def check_rule(x, kind, gap):
    assert x.shape[1:] == (4*(gap+5), 16)
    assert np.array_equal(x, np.repeat(x[:, ::4], 4, axis=1))
    assert (x[:, :4] == {"R": 4, "N": 5, "S": 6}[kind]).all()
    assert (x[:, 4:12] < 4).all()
    assert (x[::2, 4:8] == x[1::2, 8:12]).all()
    assert (x[1::2, 4:8] == x[::2, 8:12]).all()
    assert (x[::2, 12:-8] == x[1::2, 12:-8]).all()
    assert np.isin(x[:, 12:-8], [6, 7, 8, 9, 10, 11, 14, 15]).all()
    direction = (x[:, 8].astype(int)-x[:, 4]) % 4
    assert np.isin(direction, [1, 3]).all()
    answer = np.where(direction == 1, *{"R": (12, 13), "N": (13, 12), "S": (14, 15)}[kind])
    assert np.all(x[:, -8:] == answer[:, None])
    assert (answer[::2] != answer[1::2]).all()


def test_training_pairs_gaps_and_n_identity(monkeypatch):
    ids_only(monkeypatch)
    for kind in ("R", "N", "S"):
        n = S.COUNTS[kind]//4
        source = S.train(kind)
        ref = S.L.train("N") if kind == "N" else None
        for gap in (3, 4, 6, 8):
            for i in range(0, n, 64):
                block = next(source)
                assert len(block) == min(n-i, 64)
                check_rule(block, kind, gap)
                if ref:
                    np.testing.assert_array_equal(block, next(ref), strict=True)
        assert next(source, None) is None


def test_open_rules_differ_only_by_marker_and_answers(monkeypatch):
    ids_only(monkeypatch)
    assert S.KINDS == ("A", "D", "O", "Discs", "R", "N", "S")
    streams = [S.test(k) for k in ("R", "N", "S")]
    for gap in (3, 4, 6, 8, 12, 16):
        for _ in range(4):
            cases = [next(stream) for stream in streams]
            for (x, y), kind in zip(cases, ("R", "N", "S"), strict=True):
                assert x.shape == (64, 4*(3+gap), 16) and y.shape == (64, 8, 16)
                np.testing.assert_array_equal(x[:, 4:], cases[0][0][:, 4:])
                check_rule(np.concatenate([x, y], axis=1), kind, gap)
            assert (cases[2][1] == cases[0][1]+2).all()
    assert all(next(stream, None) is None for stream in streams)


def test_pixels_without_exam_reads_and_invalid_streams(monkeypatch):
    def blocked(*args):
        raise AssertionError("Training must not consult held-out or old episodes")

    for name in ("exam", "episode", "frames"):
        monkeypatch.setattr(S.P.X, name, blocked)
    monkeypatch.setattr(S.L, "test", blocked)
    for k in S.COUNTS:
        batch = next(S.train(k))
        assert batch.shape == (64, 32, 64, 64)
        assert batch.flags.c_contiguous and batch.dtype == np.uint8
        np.testing.assert_array_equal(batch, next(S.train(k)))
    h, y = next(S.test("S"))
    assert h.shape == (64, 24, 64, 64) and y.shape == (64, 8, 64, 64)
    assert h.flags.c_contiguous and y.flags.c_contiguous and h.dtype == y.dtype == np.uint8
    with pytest.raises(ValueError):
        next(S.train("Discs"))


def test_reject_repeated_sources_across_training_and_exams(monkeypatch):
    S.disjoint()
    with monkeypatch.context() as patch:
        patch.setattr(S, "_boards", lambda k: S.P._boards(False)[:1000])
        with pytest.raises(ValueError, match="Overlap"):
            S.disjoint()
    original = S._clips
    def overlap(kind, gap):
        out = original(kind, gap)
        out[0, 1] = S.L._clips("R", gap, True)[20, 2]
        return out
    monkeypatch.setattr(S, "_clips", overlap)
    with pytest.raises(ValueError, match="Overlapping cue"):
        S.disjoint()

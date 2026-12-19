"""Task 00215. Paired forecasts after a hidden switch and their archive checks."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import auto_mask_forecast as M


@pytest.mark.parametrize("domain", M.A.ROUTES)
def test_probe_origins_and_uninterrupted_history(domain):
    for offset in M.A.OFFSETS:
        e, s, g = M.starts(domain, offset)
        assert len(e) == (256 if offset == 63 else 248)
        assert np.all(g % 125 == offset)
        np.testing.assert_array_equal((g // 125 + e) % 2, np.full(len(e), domain == "discs"))
        np.testing.assert_array_equal(s, 200 + g // 250 * 125 - 63 + offset)
        if offset != 63:
            assert g.min() >= 125

    # Preserve the last 23 frames of the other world, with no future or other copy.
    stream = np.arange(2*180, dtype=np.int32).reshape(2, 180, 1, 1).astype(np.uint8)

    def dream(past, horizon):
        assert horizon == 32 and past.dtype == torch.uint8
        np.testing.assert_array_equal(past.numpy(), stream[::-1, 102:126])
        return past[:, -1:].expand(-1, horizon, -1, -1)

    model = SimpleNamespace(model=SimpleNamespace(dream=dream))
    frames = M.predictions(model, stream, np.array([1, 0]), np.array([125, 125]))
    np.testing.assert_array_equal(frames[:, -1], stream[::-1, 125])


def fake_raw(domain, route, e, s, g):
    kinds = np.repeat(M.E.KINDS[domain], 2 if domain == "discs" else 1)
    shape = (len(kinds), len(e), 3)
    dist = np.ones(shape)
    found = np.full(shape, domain == route)
    a = dict(e=e, s=s, g=g, kinds=kinds, ticks=np.array(M.C.TICKS), dist=dist, found=found,
             sq=np.full((len(e), 3), float(domain != route)))
    if domain == "discs":
        a.update(cdist=dist, cfound=found, area=np.ones(shape))
    return a


@pytest.mark.parametrize("seed", (1, 2))
def test_selected_rows_resumption_and_exact_archive(tmp_path, monkeypatch, seed):
    previous, out, mixed = (tmp_path / d for d in ("previous", "out", "mixed"))
    marks = {d: {name: d+name for name in M.E.EXAMS} for d in M.A.ROUTES}
    monkeypatch.setattr(M.F, "marks", lambda _: marks)
    monkeypatch.setattr(M.A, "digests", lambda *args: ["a", "b"])
    monkeypatch.setattr(M.A, "exams", lambda *_: {d: d for d in M.A.ROUTES})
    monkeypatch.setattr(M.A, "stream", lambda _: None)
    monkeypatch.setattr(M.F, "adapter", lambda *args: SimpleNamespace(route=args[-1], close=lambda: None))
    calls = []

    def score(model, stream, exam, e, s, g):
        calls.append((model.route, exam))
        return fake_raw(exam, model.route, e, s, g)

    monkeypatch.setattr(M, "score", score)
    args = out, previous, mixed, seed, "work"
    with pytest.raises(ValueError, match="choices"):
        M.evaluate(*args)
    assert not calls
    path, lock = M.A.record(out, mixed, seed, "work")
    error = np.zeros((16, 4000, 2), np.int64)
    error[:, :31] = -1
    error[:, 31::2, 0] = 1
    choice = error.argmin(axis=-1).astype(np.int8)
    choice[:, :31] = -1
    M.E.save(path, dict(choice=choice, error=error), dict(lock, weights=["a", "b"]))
    for d in M.A.ROUTES:
        last = "court" if seed == 2 else "discs"
        old, meta = next(M.F.records(previous, "Routed", seed, 240000, last, d, marks))
        ref = fake_raw(d, d, *M.starts(d, 63))
        del ref["g"]
        marker = dict(meta, held={kind: [1.]*3 for kind in M.E.KINDS[d]})
        M.E.save(old, ref, marker)
    M.evaluate(*args)
    M.evaluate(*args)
    assert len(calls) == 28
    for domain in M.A.ROUTES:
        kind = M.E.KINDS[domain][0]
        for offset in (0, 63):
            got = M.readings(*args, domain, offset)
            assert got[domain][kind] == [1.]*3
            e, _, g = M.starts(domain, offset)
            hits = choice[e, g] == M.A.ROUTES.index(domain)
            assert got["auto"][kind] == [hits.mean()]*3
            np.testing.assert_array_equal(got["auto"]["lost"], [(~hits).mean()]*3)
    # A changed pixel error leaves held scores intact. Raw equality must still catch it.
    ref["sq"][0, 0] += 1
    M.E.save(old, ref, marker)
    with pytest.raises(AssertionError, match="sq"):
        M.readings(*args, "discs", 63)
    monkeypatch.setattr(M.A, "digests", lambda *args: ["changed", "b"])
    with pytest.raises(ValueError, match="weights"):
        M.evaluate(*args)


def test_score_aligns_both_readers_with_shifted_future(monkeypatch):
    e, s, g = np.array([0, 1]), np.array([137, 265]), np.array([125, 253])
    stream = np.arange(2*300, dtype=np.int32).reshape(2, 300, 1, 1).astype(np.uint8)
    exam = SimpleNamespace(kind="watch", frames=np.roll(stream, 12, axis=1),
                           things=lambda copies, t: [t] * 4)
    ticks = []

    def read_things(exam, copies, before, forecast):
        np.testing.assert_array_equal(copies, e)
        np.testing.assert_array_equal(forecast[:, 0], exam.frames[e, before + 1])
        ticks.append(before - s + 1)
        dist = np.zeros((4, len(e), 1))
        return dist, dist == 0, ["food", "food", "poison", "poison"]

    def centre(f, t):
        np.testing.assert_array_equal(f, exam.frames[e, t])
        return np.zeros(len(e)), np.ones(len(e), bool), t

    monkeypatch.setattr(M.E.W, "read_things", read_things)
    monkeypatch.setattr(M.E.TW, "centre", centre)
    model = SimpleNamespace(model=SimpleNamespace(dream=lambda x, n: x[:, -1:] + torch.arange(
        1, n+1, dtype=torch.uint8)[None, :, None, None]))
    a = M.score(model, stream, exam, e, s, g)
    np.testing.assert_array_equal(np.stack(ticks, 1), [[8, 16, 32]] * 2)
    np.testing.assert_array_equal(a["area"][0], s[:, None] + [8, 16, 32])
    assert a["found"].shape == (4, 2, 3) and not a["sq"].any()

"""Task 00165: matched pairs of stretches with a disc hidden in both (twins.py; numpy, no card).

The drawing is the world's own; a pair's two stretches show the same frame at tick T and differ before and after in
nothing but the one disc, which in stretch B is where stretch A has it as many ticks on the other side of T; the band
hides the disc in both for the ticks asked, and is the same for both; the readings are right where the answer is
known (the truth, the other stretch's frame, one picture for both); a painter given the same input for both reads
exactly chance."""
import json
import os
import sys

import numpy as np
import pytest

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)

import twins as T  # noqa: E402
import wm_measures as W  # noqa: E402
from world import make_config, make_world  # noqa: E402
from world.circle_world import wrap_delta  # noqa: E402

ENV = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))["env"]


@pytest.fixture(scope="module")
def exam():
    return W.Exam(ENV, seed=5, copies=6, ticks=520, starts=(20,))


@pytest.fixture(scope="module")
def made(exam):
    pr = T.pairs(exam, per_kind=12)
    return pr, T.stretches(exam, pr)


def test_the_drawing_is_the_worlds_own(exam):
    e, t = np.repeat(np.arange(exam.E), 5), np.tile(np.array([0, 3, 77, 300, 519]), exam.E)
    assert np.array_equal(T.render(exam, e, t), exam.frames[e, t])
    w = make_world(3, make_config(ENV, auto_reset=True), seed=11)               # and a world's own frames, after some ticks
    for _ in range(40):
        w.step(np.zeros((3, 3)))

    class Like:                                                                 # what render reads of an exam
        cfg, S, kinds, chk, rad, dot_val = w.config, int(w.config.size), w.kind, w._chk, w.rad, w.dot_val
        state = dict(pos=w.pos[:, None], dots=w.dot_pos[:, None])

    assert np.array_equal(T.render(Like, np.arange(3), np.zeros(3, int)), w.observe()["image"][..., 0])
    without = T.render(exam, e, t, skip=np.zeros(len(e), int))                   # a disc left out: only its pixels change
    th = exam.things(e, t)[0]
    assert np.array_equal(without, th["B"]) and (without != exam.frames[e, t]).any()


def test_a_pair_differs_in_one_disc_and_shares_the_frame_at_T(exam, made):
    pr, (A, B, span, pa, pb) = made
    P, w = len(pr["e"]), pr["watch"]
    assert P >= 8 and set(pr["kind"]) == {0, 1} and list(span) == list(range(-(w - 1), pr["after"] + 1))
    assert np.ptp(pr["t"][pr["kind"] == 1]) > 250                                # spread over the exam's ticks, not the first found
    assert np.array_equal(A[:, w - 1], B[:, w - 1])                              # the common frame
    assert np.array_equal(A, exam.frames[pr["e"][:, None], pr["t"][:, None] + span[None]])
    S = float(exam.S)
    for k, u in enumerate(span):
        # stretch B has the disc where A has it as many ticks on the other side of T
        if abs(u) < w:                                                           # (while A flies free on that side too)
            mirror = exam.state["pos"][pr["e"], pr["t"] - u, pr["j"]]
            d = wrap_delta(pb[:, k], mirror, S)
            assert np.hypot(d[:, 0], d[:, 1]).max() < 1e-6
        if u == 0:
            continue
        assert (A[:, k] != B[:, k]).any(axis=(1, 2)).all()                       # they differ at every other tick
        px = np.arange(exam.S) + 0.5
        near = np.zeros(A[:, k].shape, bool)
        for place in (pa[:, k], pb[:, k]):                                       # and only where the disc is in one or the other
            dx = wrap_delta(px[None, None, :], place[:, 0, None, None], S)
            dy = wrap_delta(px[None, :, None], place[:, 1, None, None], S)
            near |= dx * dx + dy * dy <= (pr["rad"] ** 2)[:, None, None]
        assert not ((A[:, k] != B[:, k]) & ~near).any()
    for k, u in enumerate(span):                                                 # in stretch B the disc is clear of every other disc
        others = exam.state["pos"][pr["e"], pr["t"] + u]                         # [P, K, 2]
        d = wrap_delta(pb[:, k][:, None], others, S)
        gap = np.hypot(d[..., 0], d[..., 1]) - pr["rad"][:, None] - exam.rad[pr["e"]]
        gap[np.arange(P), pr["j"]] = np.inf
        assert gap.min() > T.MARGIN
    # the disc flies free in both: its steps are one step, turned round in B
    step_a = wrap_delta(pa[:, 1:], pa[:, :-1], S)
    step_b = wrap_delta(pb[:, 1:], pb[:, :-1], S)
    assert np.abs(step_a - pr["vel"][:, None]).max() < 1e-6 and np.abs(step_b + pr["vel"][:, None]).max() < 1e-6
    speed = np.hypot(pr["vel"][:, 0], pr["vel"][:, 1])
    assert np.allclose(speed[pr["kind"] == 0], ENV["food_speed"]) and np.allclose(speed[pr["kind"] == 1], ENV["poison_speed"])


def test_the_band_hides_the_disc_in_both_and_nothing_narrower_would_do(exam, made):
    pr, (A, B, span, pa, pb) = made
    w, S = pr["watch"], exam.S
    px = np.arange(S) + 0.5
    for n in (1, 4, 8, 16):
        x0, width = T.band(exam, pr, n)
        assert ((width == S) | ((width >= T.BAND_MIN) & (width <= T.BAND_MAX))).all()
        seen = T.seen_of(x0, width, S)
        assert seen.shape == (len(x0), S, S) and (seen.all(1) | ~seen.any(1)).all()   # whole columns
        for k in range(w, w + n):                                                 # ticks T + 1 .. T + n
            assert np.array_equal(A[:, k] * seen, B[:, k] * seen)
            for place in (pa[:, k], pb[:, k]):                                    # no pixel of the disc is seen
                dx = wrap_delta(px[None, None, :], place[:, 0, None, None], float(S))
                dy = wrap_delta(px[None, :, None], place[:, 1, None, None], float(S))
                assert not ((dx * dx + dy * dy <= (pr["rad"] ** 2)[:, None, None]) & seen).any()
        for k in range(w, w + n):                                                 # and the disc keeps MARGIN px from the band's edges
            for place in (pa[:, k], pb[:, k]):
                rel = np.mod(place[:, 0] - x0, S)
                inside = (rel - pr["rad"] >= T.MARGIN - 1e-9) & (width - rel - pr["rad"] >= T.MARGIN - 1e-9)
                assert (inside | (width == S)).all()
        tight = (width < S) & (width > T.BAND_MIN)                                # a band 4 px narrower on each side shows the disc
        narrow = T.seen_of(x0 + 4, width - 8, S)
        shown = np.zeros(len(x0), bool)
        for place in (pa[:, w + n - 1], pb[:, w + n - 1]):                        # at the last hidden tick, in one stretch or the other
            dx = wrap_delta(px[None, None, :], place[:, 0, None, None], float(S))
            dy = wrap_delta(px[None, :, None], place[:, 1, None, None], float(S))
            shown |= ((dx * dx + dy * dy <= (pr["rad"] ** 2)[:, None, None]) & narrow).any((1, 2))
        assert tight.any() and shown[tight].all()
    x0, width = T.band(exam, pr, 8, "all")
    assert (width == S).all() and not T.seen_of(x0, width, S).any()
    x0, width = T.band(exam, pr, 0)
    assert (width == 0).all() and T.seen_of(x0, width, S).all()
    one = T.seen_of(np.array([60]), np.array([10]), 64)[0]                       # a band over the torus's edge
    assert list(np.flatnonzero(~one[0])) == [0, 1, 2, 3, 4, 5, 60, 61, 62, 63]


def test_a_thing_is_what_the_reader_takes(exam, made):
    pr, (A, B, span, pa, pb) = made
    k = list(span).index(3)
    for sel, th in T.thing(exam, pr, 3, pa[:, k]):
        ths = exam.things(pr["e"][sel], pr["t"][sel] + 3)
        for i, j in enumerate(pr["j"][sel]):
            ref = ths[int(j)]
            assert ref["kind"] == th["kind"] and np.array_equal(ref["shape"][i], th["shape"][i]) and np.array_equal(ref["B"][i], th["B"][i])
            assert np.array_equal(ref["paintable"], th["paintable"]) and ref["paint"] == th["paint"]
        assert np.array_equal(exam.compose(th), A[sel][:, k])


def painters(A, B, w):
    def at(frames):
        return w + (frames.shape[1] - w)                                         # the place of tick T + n + 1 in a stretch

    def truth(frames, seen, cut=None):
        k = at(frames)
        own = np.concatenate([A[:, k], B[:, k]])
        return dict(pair=own, mean=own.astype(np.float32), move=None)

    def other(frames, seen, cut=None):
        k = at(frames)
        tw = np.concatenate([B[:, k], A[:, k]])
        return dict(pair=tw, mean=tw.astype(np.float32), move=None)

    def between(frames, seen, cut=None):                                        # one picture for both: half of each
        k = at(frames)
        m = (A[:, k].astype(np.float32) + B[:, k]) / 2.0
        m = np.concatenate([m, m])
        return dict(pair=np.round(m).astype(np.uint8), mean=m, move=None)

    return truth, other, between


def test_the_readings_where_the_answer_is_known(exam, made):
    pr, data = made
    A, B, span, pa, pb = data
    truth, other, between = painters(A, B, pr["watch"])
    r, arrays = T.read(exam, pr, truth, data=data)
    for mode in ("band", "all"):
        for n, cell in r["as_is"][mode].items():
            for v in cell.values():
                assert v["side_mean"] == 1.0 and v["side_pair"] == 1.0 and v["held"] == 1.0 and v["lost"] == 0.0 and v["dist_med"] == 0.0 and v["rmse"] == 0.0
    assert set(r["as_is"]["band"]) == {"0", "1", "4", "8", "16"} and set(r["as_is"]["all"]) == {"1", "4", "8", "16"}
    r, _ = T.read(exam, pr, other, data=data)
    for mode in ("band", "all"):
        for n, cell in r["as_is"][mode].items():
            for name, v in cell.items():
                assert v["side_mean"] == 0.0 and v["side_pair"] == 0.0
                if int(n) >= 4 or name == "food":                                 # the other stretch's disc is more than 2 px away
                    assert v["held"] == 0.0
    r, _ = T.read(exam, pr, between, data=data)
    for mode in ("band", "all"):
        for cell in r["as_is"][mode].values():
            for v in cell.values():
                assert v["side_mean"] == 0.5 and v["tie_mean"] == 1.0          # as near the one as the other, to the last bit
    r, _ = T.read(exam, pr, T.stay, data=data)                                   # the same picture for both: exactly chance
    for n, cell in r["as_is"]["band"].items():
        for name, v in cell.items():
            assert v["side_mean"] == 0.5 and v["side_pair"] == 0.5         # (some are ties: the frame at T lies between the two)
            if name == "food":
                assert v["held"] == (1.0 if n == "0" else 0.0)                   # 1.5 px a tick: within 2 px for one tick only
    assert T.share(np.array([True, False, False, False]), np.array([False, True, True, False])) == 0.5
    P, w = len(pr["e"]), pr["watch"]

    def bare(k):                                                                 # the frames of tick T + (k - w + 1) without the disc
        return T.render(exam, pr["e"], pr["t"] + (k - w + 1), skip=pr["j"])

    def nodisc(frames, seen, cut=None):
        k = frames.shape[1]
        f = np.concatenate([bare(k), bare(k)])
        return dict(pair=f, mean=f.astype(np.float32), move=None)

    r, _ = T.read(exam, pr, nodisc, data=data)                                   # no disc painted: lost, whatever the tick
    for mode in ("band", "all"):
        for cell in r["as_is"][mode].values():
            for v in cell.values():
                assert v["lost"] == 1.0 and v["held"] == 0.0 and v["side_mean"] == 0.5 and np.isnan(v["dist_med"])
                assert v["centre_held"] == 0.0 and np.isnan(v["centre_med"]) and np.isnan(v["area"])   # the stricter reader: nothing found either
                assert abs(v["grey_own"] - exam.cfg.bg) < 30 and v["both_mean"] == 0.0

    def half(frames, seen, cut=None):                                            # the truth for every second pair, no disc for the others
        k = frames.shape[1]
        own = np.concatenate([A[:, k], B[:, k]])
        f = np.where((np.arange(2 * P) % 2 == 0)[:, None, None], own, np.concatenate([bare(k), bare(k)]))
        return dict(pair=f, mean=f.astype(np.float32), move=None)

    r, arr = T.read(exam, pr, half, ns=(8,), modes=("band",), data=data)
    lost = ~arr["as_is_band_8_found"]
    assert lost[1::2].all() and not lost[::2].any()
    for v in r["as_is"]["band"]["8"].values():                                   # the middle distance is of the discs found only
        assert v["dist_med"] == 0.0 and 0.3 < v["lost"] < 0.7 and v["fine_med"] < 0.1

    def two(frames, seen, cut=None):                                             # sharp: its own frame; as expected values: the other stretch's
        k = frames.shape[1]
        return dict(pair=np.concatenate([A[:, k], B[:, k]]), mean=np.concatenate([B[:, k], A[:, k]]).astype(np.float32), move=None)

    r, _ = T.read(exam, pr, two, ns=(4,), modes=("band",), data=data)
    for v in r["as_is"]["band"]["4"].values():
        assert v["side_pair"] == 1.0 and v["side_mean"] == 0.0 and v["both_pair"] == 1.0 and v["none_mean"] == 1.0
        assert v["side_a_pair"] == 1.0 and v["side_b_mean"] == 0.0

    def overshoot(frames, seen, cut=None):
        """Where only its own disc is: two fifths of the pixels far too bright (194), the rest left unpainted; where
        only the other stretch's disc is: 50 grey levels of it. By the squared error this is nearer its own frame
        (12,500 a pixel against 14,900), by the absolute error nearer the other's (134 against 92)."""
        k = frames.shape[1]
        own, place, there = np.concatenate([A[:, k], B[:, k]]), np.concatenate([pa[:, k], pb[:, k]]), np.concatenate([pb[:, k], pa[:, k]])
        pr2 = {key: np.concatenate([pr[key], pr[key]]) for key in ("kind", "rad")}
        mine, theirs = T.only(exam, pr2, place, there), T.only(exam, pr2, there, place)
        f = own.astype(np.float32)
        for i in range(2 * P):
            idx = np.flatnonzero(mine[i].ravel())
            flat = f[i].ravel()
            flat[idx[:int(0.4 * len(idx))]] = 194.0
            flat[idx[int(0.4 * len(idx)):]] = float(exam.cfg.bg)
            flat[np.flatnonzero(theirs[i].ravel())] = float(exam.cfg.bg) + 50.0
        return dict(pair=np.round(f).astype(np.uint8), mean=f, move=None)

    r, _ = T.read(exam, pr, overshoot, ns=(8,), modes=("all",), data=data)       # the side is by the squared error
    assert r["as_is"]["all"]["8"]["food"]["side_mean"] == 1.0
    given = []

    def spy(frames, seen, cut=None):                                             # the cuts a painter is asked for
        given.append((frames.shape[1] - w, cut))
        return T.stay(frames, seen)

    T.read(exam, pr, spy, ns=(0, 4), modes=("band",), cuts=(None, "reset", "swap", "blank"), data=data, fine=False)
    assert given == [(0, None), (4, None), (4, ("reset", w)), (4, ("swap", w)), (0, ("reset", w - 1)), (4, ("reset", w - 1))]
    # the truth, read finely: on its place, neither behind nor aside; the ruler through two frames as seen holds a free flight
    r, arr = T.read(exam, pr, truth, ns=(8,), modes=("band",), data=data)
    for v in r["as_is"]["band"]["8"].values():
        assert v["fine_med"] < 0.1 and abs(v["along_med"]) < 0.1 and v["across_med"] < 0.1
        assert v["grey_own"] > 55 and abs(v["grey_other"] - exam.cfg.bg) < 12 and v["both_mean"] == 1.0 and v["none_mean"] == 0.0
    assert arr["as_is_band_8_shift"].shape == (2 * P, 2)

    def behind(frames, seen, cut=None):                                          # the disc painted where it was 2 ticks before
        k = frames.shape[1]
        f = np.concatenate([A[:, k - 2], B[:, k - 2]])
        return dict(pair=f, mean=f.astype(np.float32), move=None)

    r, _ = T.read(exam, pr, behind, ns=(4,), modes=("all",), data=data)
    assert r["as_is"]["all"]["4"]["food"]["along_med"] == pytest.approx(-3.0, abs=0.3)   # 1.5 px a tick, behind
    assert r["as_is"]["all"]["4"]["food"]["across_med"] < 0.3
    def nudged(frames, seen, cut=None):                                          # the disc painted .4 px to the right of its place
        k = frames.shape[1]
        out = []
        for places in (pa, pb):
            pos = exam.state["pos"][pr["e"], pr["t"] + (k - w + 1)].copy()
            pos[np.arange(P), pr["j"]] = np.mod(places[:, k] + np.array([0.4, 0.0]), exam.S)
            out.append(T.render(exam, pr["e"], pr["t"] + (k - w + 1), pos))
        f = np.concatenate(out)
        return dict(pair=f, mean=f.astype(np.float32), move=None)

    r, _ = T.read(exam, pr, nudged, ns=(4,), modes=("all",), data=data)          # the finer reader says so; the whole-pixel one cannot
    assert r["as_is"]["all"]["4"]["food"]["fine_med"] == pytest.approx(0.4, abs=0.1) and r["as_is"]["all"]["4"]["food"]["dist_med"] in (0.0, 1.0)
    ru = T.ruler(exam, pr, data=data)
    assert set(ru) == {"0", "1", "4", "8", "16"} and all(v["held"] > 0.9 for v in ru["0"].values()) and all(v["dist_med"] < 0.5 for v in ru["1"].values())
    assert ru["16"]["food"]["dist_med"] > ru["1"]["food"]["dist_med"]
    assert arrays["as_is_band_8_dist"].shape == (2 * len(pr["e"]),)


def test_the_way_of_a_painted_movement_image(exam, made):
    pr, data = made
    A, B, span, pa, pb = data
    w = pr["watch"]
    ma, mb = T.trail_of(A[:, :w + 1], 0.8), T.trail_of(B[:, :w + 1], 0.8)
    f = (A[:, :w + 1].astype(np.float32)) / 255.0                               # the trail is the frame less a fading average
    m = np.zeros_like(f[:, 0])
    for u in range(1, w + 1):
        m = f[:, u] - f[:, u - 1] + 0.8 * m
    assert np.array_equal(ma, m) and np.abs(ma - mb).max() > 0.1

    def mover(a, b):
        def paint(frames, seen, cut=None):
            k = frames.shape[1]
            own = np.concatenate([A[:, k], B[:, k]])
            return dict(pair=own, mean=own.astype(np.float32), move=np.concatenate([a, b]))
        return paint

    for a, b, way, where in ((ma, mb, 1.0, 1.0), (mb, ma, -1.0, 1.0), ((ma + mb) / 2, (ma + mb) / 2, 0.0, 1.0), (0 * ma, 0 * mb, 0.0, 0.0)):
        r, _ = T.read(exam, pr, mover(a, b), ns=(0,), modes=("band",), data=data)
        for v in r["as_is"]["band"]["0"].values():
            assert v["move"]["way"] == pytest.approx(way, abs=1e-6) and v["move"]["where"] == pytest.approx(where, abs=1e-6)
    r, _ = T.read(exam, pr, mover(ma, ma), ns=(0,), modes=("band",), data=data)   # one picture for both stretches: no way, exactly
    for v in r["as_is"]["band"]["0"].values():
        assert abs(v["move"]["way"]) < 1e-9 and v["move"]["where"] > 0.2
    S = exam.S                                                                   # right round the disc and empty elsewhere: still the right way
    px = np.arange(S) + 0.5
    here = pa[:, w - 1]
    dx = (px[None, None, :] - here[:, 0, None, None] + S / 2) % S - S / 2
    dy = (px[None, :, None] - here[:, 1, None, None] + S / 2) % S - S / 2
    near = dx * dx + dy * dy <= ((pr["rad"] + T.REACH) ** 2)[:, None, None]
    r, _ = T.read(exam, pr, mover(ma * near, mb * near), ns=(0,), modes=("band",), data=data)
    for v in r["as_is"]["band"]["0"].values():
        assert v["move"]["way"] == pytest.approx(1.0, abs=1e-6)
    assert (np.abs(ma * ~near).sum() > 1.0) and (np.abs(ma * near - mb * near).sum() > 1.0)   # (there is movement elsewhere, and the two differ near)


def test_a_court_has_no_pairs():
    court = json.load(open(os.path.join(DEV, "configs", "W1_breakout.json")))["env"]
    with pytest.raises(ValueError):
        T.pairs(W.Exam(court, seed=5, copies=1, ticks=60, starts=(20,)))


def painted_disc(exam, th, at, rad):
    """The frame without the thing, with a disc of radius rad [M] painted at `at` [M, 2] (a poison disc on the checker)."""
    S = exam.S
    px = np.arange(S, dtype=np.float64) + 0.5
    dx = wrap_delta(px[None, None, :], at[:, 0, None, None], float(S))
    dy = wrap_delta(px[None, :, None], at[:, 1, None, None], float(S))
    m = (dx * dx + dy * dy <= (rad ** 2)[:, None, None]) & th["paintable"]
    pic = th["B"].copy()
    pic[m] = int(th["paint"])
    return pic, m


def test_the_centre_rule_does_not_forgive_a_disc_painted_too_large(exam, made):
    pr, (A, B, span, pa, pb) = made
    k = list(span).index(5)
    off = np.array([3.0, 0.0])
    for sel, th in T.thing(exam, pr, 5, pa[:, k]):
        real = A[sel][:, k]
        d, found, area = T.centre(real, th)                                       # the real frame: in place, at its own size
        sh, gain = W.locate(real, th)
        assert found.all() and (d == 0).all() and (area == 1.0).all() and (sh == 0).all() and (gain > 0).all()
        pic, _ = painted_disc(exam, th, th["pos"] + np.array([3.0, -2.0]), th["rad"])   # at its own size, 3 px right and 2 up: both read it there
        d, found, area = T.centre(pic, th)
        sh, _ = W.locate(pic, th)
        assert found.all() and np.allclose(d, np.hypot(3, 2)) and np.array_equal(sh, np.tile([3, -2], (len(sh), 1)))
        bare = dict(th, B=np.full_like(th["B"], exam.cfg.bg))                     # on an empty ground (a dot under the disc is a gain of its own)
        pic, m = painted_disc(exam, bare, th["pos"] + off, th["rad"] + 4.0)       # 4 px larger and 3 px off: the true outline lies inside it
        sh, gain = W.locate(pic, bare)
        near = np.hypot(sh[:, 0], sh[:, 1])
        assert (near <= W.HOLD).all() and (gain > 0).all()                        # the project's reader: held (it forgives the size)
        assert (near == 0).all() or th["kind"] != "food"                          # (a checkered disc: the shift that covers most of the checker, near by)
        d, found, area = T.centre(pic, bare)
        assert found.all() and (np.abs(d - 3.0) < 0.8).all() and (d > W.HOLD).all()   # the centre rule: where it is painted, not held
        want = m.sum((1, 2)) / (th["shape"] & th["paintable"]).sum((1, 2))
        assert np.allclose(area, want) and (want > 1.5).all()                     # and the painted area says how much larger
        far, _ = painted_disc(exam, bare, th["pos"] + np.array([32.0, 0.0]), th["rad"])   # paint half a world away is another thing's
        small = th["rad"] < 11.5
        assert small.any() and np.allclose(T.centre(np.maximum(pic, far), bare)[2][small], want[small])
        d, found, area = T.centre(th["B"], th)                                    # nothing painted: not found, no area
        assert not found.any() and (area == 0).all()
    truth, other, between = painters(A, B, pr["watch"])
    r, arrays = T.read(exam, pr, truth, data=(A, B, span, pa, pb))
    for mode in ("band", "all"):
        for n, cell in r["as_is"][mode].items():
            for name, v in cell.items():
                assert v["centre_held"] == 1.0 and v["centre_med"] == 0.0 and v["area"] == 1.0 and v["along_abs_med"] < 0.05
                want = wrap_delta(pa[:, list(span).index(int(n) + 1)], pb[:, list(span).index(int(n) + 1)], float(exam.S))
                assert v["gap"] == pytest.approx(np.hypot(want[:, 0], want[:, 1])[pr["kind"] == exam.thing_kinds.index(name)].mean())
    assert "band_8_cdist" in "".join(arrays) and arrays["as_is_band_8_area"].shape == (2 * len(pr["e"]),)
    r, _ = T.read(exam, pr, truth, data=(A, B, span, pa, pb), cuts=("reset",))      # a control is read by the side: no second reader on it
    assert "centre_held" not in r["reset"]["band"]["8"]["food"]


def test_the_ruler_as_shown_and_read_as_a_painting_is(exam, made):
    pr, data = made
    plain, shown = T.ruler(exam, pr, data=data, read=True), T.ruler(exam, pr, data=data, shown=True, read=True)
    bare = T.ruler(exam, pr, data=data)
    for n in plain:
        assert plain[n]["food"] == shown[n]["food"]                               # a food disc shows every pixel it covers
        assert {k: plain[n]["poison"][k] for k in ("held", "dist_med")} == bare[n]["poison"] and "read_held" not in bare[n]["poison"]
        assert shown[n]["poison"]["dist_med"] != plain[n]["poison"]["dist_med"]   # a poison disc shows its checker half: another centroid
    assert shown["16"]["poison"]["dist_med"] > plain["16"]["poison"]["dist_med"]
    for kind in ("food", "poison"):                                               # one tick on, the line's disc is where the true one is
        assert plain["0"][kind]["read_held"] == 1.0 and plain["0"][kind]["centre_held"] == 1.0
    for n in plain:                                                               # drawn and read, the line holds about what its distance says
        assert abs(plain[n]["food"]["read_held"] - plain[n]["food"]["held"]) <= 0.2
        assert abs(plain[n]["food"]["centre_held"] - plain[n]["food"]["read_held"]) <= 0.1   # at its own size the two readers agree
    pr2 = {k: np.concatenate([pr[k], pr[k]]) for k in ("kind", "rad")}
    A, B, span, pa, pb = data
    place = np.concatenate([pa[:, 3], pb[:, 3]])
    food = pr2["kind"] == 0
    assert np.array_equal(T.seen_place(exam, pr2, place)[food], T.seen_place(exam, pr2, place, shown=True)[food])
    d = wrap_delta(T.seen_place(exam, pr2, place, shown=True), place, float(exam.S))
    assert (np.hypot(d[:, 0], d[:, 1])[~food] < 1.0).all() and (np.hypot(d[:, 0], d[:, 1])[~food] > 0).any()

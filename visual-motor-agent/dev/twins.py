"""Task 00165: matched pairs of stretches, and a disc hidden in both (the disc world).

A pair: stretch A is an exam's world as recorded; stretch B is the same world with ONE disc on its path turned half
round about its place at a tick T (where A has it at T - k, B has it at T + k). At tick T the two frames are the same
picture; before and after, only that disc differs. A net that is given the same input for both stretches paints the
same picture for both, so every reading of "which of the two" is then exactly chance: the test's zero.

  pairs(exam)                 the pairs: a disc that flies free from WATCH - 1 ticks before T to AFTER ticks after it, and
                              whose turned path is clear of the other discs
  stretches(exam, pr)         both stretches' frames (ticks T - WATCH + 1 .. T + AFTER) and the disc's places in them
  band(exam, pr, n)           the columns that hide the disc in both stretches for the n ticks after T (the same band for
                              both, as narrow as holds both paths with MARGIN px to spare; "all": the whole input)
  read(exam, pr, painter)     the readings, for n hidden ticks after T: the picture a painter makes of tick T + n + 1
                              (before that frame is given) against the two real frames of that tick (the side), the
                              project's reader on it (the place), a stricter reader beside it (centre: it does not
                              forgive a disc painted too large), and at n = 0 the painted movement image (the way)
  ruler(exam, pr), stay       yardsticks without a net: a straight line through the last two whole frames, and the
                              last whole frame held still

No part of a model enters: a painter is any function from frames and the pixels seen to pictures. numpy only."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from world.circle_world import _draw_dots, wrap_delta  # noqa: E402

WATCH, AFTER = 8, 17                  # whole frames ending with the common frame; ticks after it that a pair is good for
N_TICKS = (0, 1, 4, 8, 16)            # the ticks the disc is hidden for
PAIRS = 256                           # pairs a kind of disc, at most
MARGIN = 1.0                          # px to spare: between the turned path and the other discs, and round the disc under the band
BAND_MIN, BAND_MAX = 12, 56           # a band's width in the lives (state_net.BAND); wider than BAND_MAX: the whole input
REACH = 8.0                           # the movement image is read this far (px) round the disc (x_net.PART_MARGIN)
STRAIGHT = 1e-6                       # a free flight: every place within this (px) of the straight line
CENTRE_TAU = 150.0                    # the centre rule: shifts whose gain is within this of the best are equally good (vm-00145)


def render(exam, e, t, pos=None, skip=None):
    """The frames [M, S, S] (u8) of the exam's worlds e [M] at ticks t [M] by the world's own drawing (WatchWorld._frames),
    with the discs at pos [M, K, 2] (None: where they were) and, with skip [M], without that disc."""
    e, t = np.asarray(e), np.asarray(t)
    c, S, M = exam.cfg, exam.S, len(e)
    pos = exam.state["pos"][e, t] if pos is None else np.asarray(pos, np.float64)
    rad = exam.rad[e]
    px = np.arange(S, dtype=np.float64) + 0.5
    dx = wrap_delta(px[None, None, None, :], pos[..., 0, None, None], float(S))
    dy = wrap_delta(px[None, None, :, None], pos[..., 1, None, None], float(S))
    inside = dx * dx + dy * dy <= (rad ** 2)[..., None, None]                    # [M, K, S, S]
    if skip is not None:
        inside[np.arange(M), np.asarray(skip)] = False
    food = inside[:, exam.kinds == 0].any(1)
    poison = inside[:, exam.kinds == 1].any(1) & exam.chk[None]
    img = np.full((M, S, S, 3), c.bg, np.uint8)
    img[food | poison] = c.grey
    if c.dots:
        _draw_dots(img, exam.state["dots"][e, t], exam.dot_val[e], int(c.dot_size), np.array((c.bg,) * 3, np.uint8))
    return img[..., 0]


def pairs(exam, per_kind=PAIRS, watch=WATCH, after=AFTER, every=5):
    """The pairs of an exam (the disc world): e, t (the tick T of the common frame), j (the disc), kind (0 food, 1
    poison), vel [P, 2] (the disc's step a tick in stretch A), rad [P]. A disc is taken at T if its places from tick
    T - watch + 1 to T + after lie on one straight line (no turn and no push), and if on the line turned half round
    about its place at T it stays more than MARGIN px clear of every other disc as recorded. Up to per_kind a kind,
    spread evenly over the candidates in the order of (T, copy, disc)."""
    if exam.kind != "watch":
        raise ValueError("matched pairs are made in the disc world (a court's things cannot be turned round)")
    pos, S = exam.state["pos"], float(exam.S)                                    # [E, T, K, 2]
    E, T, K = pos.shape[:3]
    span = np.arange(-(watch - 1), after + 1)                                     # ticks about T
    out = {k: [] for k in ("e", "t", "j", "kind", "vel", "rad")}
    for kind in (0, 1):
        cand = []
        for t in range(max(exam.first, watch), T - after - 1, int(every)):
            p = pos[:, t + span]                                                 # [E, U, K, 2]
            v = wrap_delta(pos[:, t], pos[:, t - 1], S)                          # [E, K, 2]
            line = np.mod(pos[:, t][:, None] + span[None, :, None, None] * v[:, None], S)
            dev = wrap_delta(p, line, S)
            free = (np.hypot(dev[..., 0], dev[..., 1]) < STRAIGHT).all(1)        # [E, K]
            turned = np.mod(pos[:, t][:, None] - span[None, :, None, None] * v[:, None], S)   # the path turned half round
            for e in range(E):
                for j in np.flatnonzero(exam.kinds == kind):
                    if not free[e, j] or np.hypot(*v[e, j]) < 1e-9:
                        continue
                    d = wrap_delta(turned[e, :, j][:, None], p[e], S)            # [U, K, 2]: to every disc as recorded
                    gap = np.hypot(d[..., 0], d[..., 1]) - exam.rad[e, j] - exam.rad[e][None]
                    gap[:, j] = np.inf
                    if gap.min() > MARGIN:
                        cand.append((t, e, int(j)))
        if len(cand) > per_kind:
            cand = [cand[i] for i in np.linspace(0, len(cand) - 1, per_kind).round().astype(int)]
        for t, e, j in cand:
            out["e"].append(e), out["t"].append(t), out["j"].append(j), out["kind"].append(kind)
            out["vel"].append(wrap_delta(pos[e, t, j], pos[e, t - 1, j], S)), out["rad"].append(exam.rad[e, j])
    return dict(e=np.array(out["e"], int), t=np.array(out["t"], int), j=np.array(out["j"], int), kind=np.array(out["kind"], int),
                vel=np.array(out["vel"], np.float64).reshape(-1, 2), rad=np.array(out["rad"], np.float64), watch=int(watch), after=int(after))


def places(exam, pr, ticks):
    """The tested disc's places [P, U, 2] at ticks T + ticks [U] in stretch A (as recorded) and in stretch B (turned)."""
    e, t, j, S = pr["e"], pr["t"], pr["j"], float(exam.S)
    u = np.asarray(ticks)
    here = exam.state["pos"][e, t, j]                                             # [P, 2]
    a = exam.state["pos"][e[:, None], t[:, None] + u[None], j[:, None]]
    b = np.mod(here[:, None] - u[None, :, None] * pr["vel"][:, None], S)
    return a, b


def stretches(exam, pr):
    """Both stretches' frames [P, U, S, S] (u8) at ticks T - watch + 1 .. T + after, the ticks about T [U], and the
    disc's places in A and in B [P, U, 2]. Stretch A is drawn anew and must be the exam's own frames."""
    e, t, j = pr["e"], pr["t"], pr["j"]
    span = np.arange(-(pr["watch"] - 1), pr["after"] + 1)
    P, U = len(e), len(span)
    pa, pb = places(exam, pr, span)
    A, B = np.zeros((P, U, exam.S, exam.S), np.uint8), np.zeros((P, U, exam.S, exam.S), np.uint8)
    for k, u in enumerate(span):
        A[:, k] = render(exam, e, t + u)
        pos = exam.state["pos"][e, t + u].copy()
        pos[np.arange(P), j] = pb[:, k]
        B[:, k] = render(exam, e, t + u, pos)
    if not np.array_equal(A, exam.frames[e[:, None], t[:, None] + span[None]]):
        raise RuntimeError("stretch A drawn anew is not the exam's own frames")
    return A, B, span, pa, pb


def band(exam, pr, n, mode="band"):
    """The columns hidden in both stretches for the n ticks after T: x0 [P] (the first hidden column) and width [P]
    (0: nothing hidden; S: the whole input). "band": as narrow as holds the disc in both stretches at ticks T + 1 ..
    T + n with MARGIN px to spare on each side, and no narrower than the lives' narrowest; wider than the lives'
    widest band: the whole input. "all": the whole input."""
    S, P = exam.S, len(pr["e"])
    if n == 0:
        return np.zeros(P, int), np.zeros(P, int)
    if mode == "all":
        return np.zeros(P, int), np.full(P, S, int)
    x = exam.state["pos"][pr["e"], pr["t"], pr["j"]][:, 0]
    half = pr["rad"] + np.abs(pr["vel"][:, 0]) * n + MARGIN
    lo, hi = np.floor(x - half).astype(int), np.ceil(x + half).astype(int)
    width = np.maximum(hi - lo, BAND_MIN)
    lo = lo - (width - (hi - lo)) // 2
    whole = width > BAND_MAX
    return np.where(whole, 0, np.mod(lo, S)), np.where(whole, S, width)


def seen_of(x0, width, S):
    """The pixels seen [..., S, S] (bool) under bands of columns: a column c is hidden if (c - x0) mod S < width."""
    col = np.arange(S)
    hidden = np.mod(col - np.asarray(x0)[..., None], S) < np.asarray(width)[..., None]
    return np.broadcast_to(~hidden[..., None, :], hidden.shape[:-1] + (S, S))


def thing(exam, pr, tick, place):
    """The tested disc at ticks T + tick, drawn at place [P, 2], as the project's reader takes a thing (Exam.things): B is
    the frame without it (the other discs and the dots as recorded)."""
    e, t, j, S = pr["e"], pr["t"] + int(tick), pr["j"], exam.S
    px = np.arange(S, dtype=np.float64) + 0.5
    dx = wrap_delta(px[None, None, :], place[:, 0, None, None], float(S))
    dy = wrap_delta(px[None, :, None], place[:, 1, None, None], float(S))
    shape = dx * dx + dy * dy <= (pr["rad"] ** 2)[:, None, None]
    out = []
    for kind in (0, 1):                                                           # the reader takes one paintable mask a call
        sel = pr["kind"] == kind
        paintable = exam.chk if kind == 1 else np.ones((S, S), bool)
        out.append((sel, dict(kind=exam.thing_kinds[kind], shape=shape[sel], paintable=paintable, paint=float(exam.cfg.grey),
                              B=render(exam, e[sel], t[sel], skip=j[sel]) if sel.any() else np.zeros((0, S, S), np.uint8),
                              ok=np.ones(int(sel.sum()), bool), wrap=True, axis="xy", pos=place[sel], rad=pr["rad"][sel])))
    return out


def side(pic, own, other):
    """Of two real frames, is a picture nearer its own? right [M] (bool), tie [M] (bool): by the summed squared error."""
    p = np.asarray(pic, np.float64)
    a = ((p - np.asarray(own, np.float64)) ** 2).sum((-2, -1))
    b = ((p - np.asarray(other, np.float64)) ** 2).sum((-2, -1))
    return a < b, a == b


def share(right, tie):
    """The share that are right, a tie counted a half (.5: chance)."""
    return float((right + 0.5 * tie).mean()) if len(right) else float("nan")


def trail_of(frames, fade):
    """The movement image [M, S, S] (-1 .. 1) of the last of frames [M, U, S, S] (u8), from the first on (whose own is 0)."""
    f = frames.astype(np.float32) / 255.0
    m = np.zeros_like(f[:, 0])
    for u in range(1, f.shape[1]):
        m = f[:, u] - f[:, u - 1] + fade * m
    return m


def centre(F, th, tau=CENTRE_TAU, reach=8):
    """A stricter reader beside the project's (vm-00145's centre rule). The project's reader (wm_measures.locate) takes,
    among the whole-pixel shifts of the thing's TRUE shape with the best gain, the one nearest the true place: a disc
    painted larger than it is reads as in place wherever the true outline lies inside the painted one. Here the place
    is the CENTRE of the equally good shifts (gain within tau of the best, within `reach` px each way); with the thing
    painted at its own size the two rules are one. th: a thing as twins.thing gives it (with pos and rad). Returns
    dist [M] (px from the true place), found [M] (the best gain is above 0) and area [M]: the pixels within
    rad + reach px of the true place that are nearer the thing's paint than the frame without it, as a share of the
    pixels the thing itself paints (1: painted at its own size; above 1: larger)."""
    F, B = np.asarray(F, np.float64), th["B"].astype(np.float64)
    S = F.shape[-1]
    G = (np.abs(F - B) - np.abs(F - float(th["paint"]))) * th["paintable"]
    shape = th["shape"].astype(np.float64)
    C = np.fft.irfft2(np.fft.rfft2(G) * np.conj(np.fft.rfft2(shape)), s=(S, S))   # C[m, dy, dx] = sum G(x) shape(x - d): the reader's gain
    d = np.arange(-reach, reach + 1)
    dy, dx = [a.ravel() for a in np.meshgrid(d, d, indexing="ij")]
    g = np.round(C[:, dy % S, dx % S], 3)
    best = g.max(1)
    eq = g >= best[:, None] - float(tau)
    k = eq.sum(1)
    dist = np.hypot((eq * dx[None]).sum(1) / k, (eq * dy[None]).sum(1) / k)
    px = np.arange(S, dtype=np.float64) + 0.5
    ex = wrap_delta(px[None, None, :], th["pos"][:, 0, None, None], float(S))
    ey = wrap_delta(px[None, :, None], th["pos"][:, 1, None, None], float(S))
    near = ex * ex + ey * ey <= ((th["rad"] + reach) ** 2)[:, None, None]
    own = (th["shape"] & th["paintable"]).sum((1, 2))
    area = ((G > 0) & near).sum((1, 2)) / np.maximum(own, 1)
    return dist, best > 0, area


CUTS = dict(reset=("reset", 0), swap=("swap", 0), blank=("reset", -1))   # a control: what is done to what is carried, and how many
#                                       ticks before the first hidden one (blank: before the common frame itself is given)


def only(exam, pr2, place, other):
    """The pixels a disc paints at `place` [M, 2] and not at `other` [M, 2] (its own radius; a poison disc paints the
    view's checker only): [M, S, S] bool."""
    S = exam.S
    px = np.arange(S, dtype=np.float64) + 0.5

    def disc(c):
        dx = wrap_delta(px[None, None, :], c[:, 0, None, None], float(S))
        dy = wrap_delta(px[None, :, None], c[:, 1, None, None], float(S))
        return dx * dx + dy * dy <= (pr2["rad"] ** 2)[:, None, None]

    paints = np.where((pr2["kind"] == 1)[:, None, None], exam.chk[None], True)
    return disc(place) & ~disc(other) & paints


def read(exam, pr, painter, ns=N_TICKS, modes=("band", "all"), cuts=(None,), fade=0.8, data=None, fine=True):
    """The readings of a painter on the pairs. painter(frames [2P, L, S, S] u8, seen [2P, L, S, S] bool, cut) gives the
    pictures of the tick after the last one given: dict(pair [2P, S, S] u8, mean [2P, S, S] in grey levels, move
    [2P, S, S] in -1 .. 1 or None); the first P are stretch A's, the others stretch B's. cuts: None (as it is) and names
    of CUTS: "reset" (what is carried is emptied before the first hidden tick), "swap" (it is exchanged between the two
    stretches of a pair there), "blank" (it is emptied before the common frame: the net is given that frame and the
    hidden ticks and nothing of the disc's coming). Returns the summary {cut: {mode: {n: {kind: ...}}}} and the arrays
    by painting. Per kind: the side with both decodings (the share of the 2P paintings nearer their own real frame of
    tick T + n + 1 than the other stretch's, a tie a half), for stretch A and B apart, and by pair (both paintings
    right, neither); the mean painted grey where only its own disc is and where only the other stretch's is; the
    project's reader on the sharp painting (held within 2 px, lost, the middle distance) and, as it is, the finer
    reader (the middle distance to a fraction of a pixel, and the shift along the disc's own way, below 0: behind, and
    across it), and the stricter reader (centre(): held within 2 px by the centre of the equally good places, its
    middle distance, and the painted area as a share of the disc's own); gap: the mean distance (px, on the torus)
    between the two stretches' discs at the tick read."""
    import wm_measures as W
    from x_net import shares, two_ways
    A, B, span, pa, pb = data if data is not None else stretches(exam, pr)
    P, S, w = len(pr["e"]), exam.S, pr["watch"]
    at = {int(u): k for k, u in enumerate(span)}
    kinds = [exam.thing_kinds[k] for k in (0, 1)]
    pr2 = {k: np.concatenate([pr[k], pr[k]]) for k in ("e", "t", "j", "kind", "rad")}
    kind2 = pr2["kind"]
    way = np.concatenate([pr["vel"], -pr["vel"]])
    way = way / np.hypot(way[:, 0], way[:, 1])[:, None]                           # each stretch's own direction
    res, arrays = {}, dict(e=pr["e"], t=pr["t"], j=pr["j"], kind=pr["kind"], rad=pr["rad"], vel=pr["vel"])
    for cut in cuts:
        cname = cut or "as_is"
        res[cname] = {}
        for mode in modes:
            res[cname][mode] = {}
            for n in ns:
                if n + 1 > pr["after"] or (mode == "all" and n == 0 and "band" in modes) or (cut in ("reset", "swap") and n == 0):
                    continue
                x0, width = band(exam, pr, n, mode)
                L = w + n
                seen = np.ones((P, L, S, S), bool)
                if n:
                    seen[:, w:] = seen_of(x0, width, S)[:, None]
                fa, fb = A[:, :L], B[:, :L]
                if not np.array_equal(fa[:, w - 1], fb[:, w - 1]) or not np.array_equal(fa[:, w:] * seen[:, w:], fb[:, w:] * seen[:, w:]):
                    raise RuntimeError("a pair's common frame or hidden inputs differ (n %d, %s)" % (n, mode))
                got = painter(np.concatenate([fa, fb]), np.concatenate([seen, seen]), (CUTS[cut][0], w + CUTS[cut][1]) if cut else None)
                k1 = at[n + 1]
                ta, tb = A[:, k1], B[:, k1]                                       # the two real frames of tick T + n + 1
                own, other = np.concatenate([ta, tb]), np.concatenate([tb, ta])
                place, there = np.concatenate([pa[:, k1], pb[:, k1]]), np.concatenate([pb[:, k1], pa[:, k1]])
                dist, found, shift = np.full(2 * P, np.nan), np.zeros(2 * P, bool), np.full((2 * P, 2), np.nan)
                cdist, area = np.full(2 * P, np.nan), np.full(2 * P, np.nan)
                for sel, th in thing(exam, pr2, n + 1, place):
                    if sel.any():
                        sh, gain = W.locate(got["pair"][sel], th)
                        dist[sel], found[sel] = np.hypot(sh[:, 0], sh[:, 1]), gain > 0
                        if not cut:
                            cdist[sel], _, area[sel] = centre(got["pair"][sel], th)
                        if fine and not cut:
                            shift[sel] = W.locate_fine(got["pair"][sel], th, sh)[0]
                held = found & (dist <= W.HOLD)
                cheld = found & (cdist <= W.HOLD)
                dd = wrap_delta(pa[:, k1], pb[:, k1], float(S))
                gap = np.hypot(dd[:, 0], dd[:, 1])
                sides = {d: side(got[d], own, other) for d in ("pair", "mean")}
                err = ((np.asarray(got["pair"], np.float64) - own) ** 2).sum((-2, -1))
                mine, theirs = only(exam, pr2, place, there), only(exam, pr2, there, place)
                gm = np.asarray(got["mean"], np.float64)
                grey_own = (gm * mine).sum((1, 2)) / np.maximum(mine.sum((1, 2)), 1)
                grey_other = (gm * theirs).sum((1, 2)) / np.maximum(theirs.sum((1, 2)), 1)
                apart = (mine.sum((1, 2)) > 0) & (theirs.sum((1, 2)) > 0)
                fdist = np.hypot(shift[:, 0], shift[:, 1])
                along, across = (shift * way).sum(1), np.abs(shift[:, 0] * way[:, 1] - shift[:, 1] * way[:, 0])
                cell = {}
                for kd, name in enumerate(kinds):
                    m, mp = kind2 == kd, pr["kind"] == kd
                    med = lambda v, sel=m & found: float(np.median(v[sel])) if sel.any() else float("nan")   # noqa: E731
                    q = dict(pairs=int(mp.sum()), held=float(held[m].mean()) if m.any() else float("nan"),
                             lost=float((~found[m]).mean()) if m.any() else float("nan"), dist_med=med(dist),
                             rmse=float(np.sqrt(err[m].mean() / S ** 2)) if m.any() else float("nan"),
                             whole=float((width[mp] >= S).mean()) if n and m.any() else 0.0,
                             band=float(width[mp].mean()) if n and m.any() else 0.0,
                             grey_own=float(grey_own[m & apart].mean()) if (m & apart).any() else float("nan"),
                             grey_other=float(grey_other[m & apart].mean()) if (m & apart).any() else float("nan"))
                    for d in sides:
                        r, t = sides[d]
                        ra, rb, ta_, tb_ = r[:P][mp], r[P:][mp], t[:P][mp], t[P:][mp]
                        q["side_" + d], q["tie_" + d] = share(r[m], t[m]), float(t[m].mean()) if m.any() else float("nan")
                        q["side_a_" + d], q["side_b_" + d] = share(ra, ta_), share(rb, tb_)
                        q["both_" + d] = float((ra & rb).mean()) if mp.any() else float("nan")
                        q["none_" + d] = float((~(ra | ta_) & ~(rb | tb_)).mean()) if mp.any() else float("nan")
                    q["gap"] = float(gap[mp].mean()) if mp.any() else float("nan")
                    if not cut:
                        q.update(centre_held=float(cheld[m].mean()) if m.any() else float("nan"), centre_med=med(cdist), area=med(area),
                                 area_mean=float(area[m & found].mean()) if (m & found).any() else float("nan"))
                    if fine and not cut:
                        q.update(fine_med=med(fdist), along_med=med(along), across_med=med(across), along_abs_med=med(np.abs(along)))
                    if n == 0 and got.get("move") is not None and m.any():   # the way of the painted movement image, read round the disc's place at T
                        ma, mb = trail_of(A[:, :k1 + 1], fade), trail_of(B[:, :k1 + 1], fade)
                        mo, mt = np.concatenate([ma, mb]), np.concatenate([mb, ma])
                        mid = np.concatenate([pa[:, w - 1], pb[:, w - 1]])   # the same place for both stretches: one picture for both reads no way, exactly
                        sums = two_ways(mo[m], mt[m], got["move"][m], mid[m], pr2["rad"][m] + REACH, True)
                        q["move"] = shares(sums)
                    cell[name] = q
                res[cname][mode][str(n)] = cell
                key = "%s_%s_%d_" % (cname, mode, n)
                arrays.update({key + "dist": dist.astype(np.float32), key + "found": found, key + "err": err.astype(np.float32),
                               key + "width": width.astype(np.int16), key + "x0": x0.astype(np.int16),
                               key + "grey_own": grey_own.astype(np.float32), key + "grey_other": grey_other.astype(np.float32), key + "apart": apart,
                               **{key + "right_" + d: sides[d][0] for d in sides}, **{key + "tie_" + d: sides[d][1] for d in sides}})
                if not cut:
                    arrays.update({key + "cdist": cdist.astype(np.float32), key + "area": area.astype(np.float32)})
                if fine and not cut:
                    arrays[key + "shift"] = shift.astype(np.float32)
    return res, arrays


def seen_place(exam, pr2, place, shown=False):
    """A disc's place as a frame shows it [M, 2]: the centroid, on the torus, of the pixels it covers when it is at
    `place` (wm_measures.seen_places' reading). shown: of the pixels the frame shows of it (a poison disc paints the
    view's checker only: about half of what it covers)."""
    S = exam.S
    px = np.arange(S, dtype=np.float64) + 0.5
    dx = wrap_delta(px[None, None, :], place[:, 0, None, None], float(S))
    dy = wrap_delta(px[None, :, None], place[:, 1, None, None], float(S))
    m = dx * dx + dy * dy <= (pr2["rad"] ** 2)[:, None, None]
    if shown:
        m = m & np.where((pr2["kind"] == 1)[:, None, None], exam.chk[None], True)
    ang = 2.0 * np.pi * px / S
    x = np.angle((m.sum(1) * np.exp(1j * ang)).sum(1)) / (2.0 * np.pi) * S
    y = np.angle((m.sum(2) * np.exp(1j * ang)).sum(1)) / (2.0 * np.pi) * S
    return np.stack([np.mod(x, S), np.mod(y, S)], 1)


def ruler(exam, pr, ns=N_TICKS, data=None, shown=False, read=False):
    """A yardstick without a net: the straight line through the disc's places as the last two whole frames (ticks T - 1
    and T) show them, carried on to tick T + n + 1; its distance from the true place there, for both stretches. Per n
    and kind: held (within 2 px) and the middle distance (px). shown: the places are the centroids of the pixels the
    frames show (seen_place). read: besides, the line's disc is drawn at its place into the frame without it and read
    as a net's painting is: read_held (the project's reader), centre_held (centre())."""
    import wm_measures as W
    A, B, span, pa, pb = data if data is not None else stretches(exam, pr)
    S, w = float(exam.S), pr["watch"]
    at = {int(u): k for k, u in enumerate(span)}
    pr2 = {k: np.concatenate([pr[k], pr[k]]) for k in ("e", "t", "j", "kind", "rad")}
    p0 = seen_place(exam, pr2, np.concatenate([pa[:, w - 2], pb[:, w - 2]]), shown)
    p1 = seen_place(exam, pr2, np.concatenate([pa[:, w - 1], pb[:, w - 1]]), shown)
    step = wrap_delta(p1, p0, S)
    out = {}
    for n in ns:
        true = np.concatenate([pa[:, at[n + 1]], pb[:, at[n + 1]]])
        line = np.mod(p1 + (n + 1) * step, S)
        d = wrap_delta(line, true, S)
        dist = np.hypot(d[:, 0], d[:, 1])
        out[str(n)] = {name: dict(held=float((dist[pr2["kind"] == kd] <= 2.0).mean()), dist_med=float(np.median(dist[pr2["kind"] == kd])))
                       for kd, name in enumerate(exam.thing_kinds) if (pr2["kind"] == kd).any()}
        if read:
            pos = exam.state["pos"][pr2["e"], pr2["t"] + n + 1].copy()
            pos[np.arange(len(line)), pr2["j"]] = line
            pic = render(exam, pr2["e"], pr2["t"] + n + 1, pos)                   # the other discs as recorded, the tested one on the line
            for kd, (sel, th) in enumerate(thing(exam, pr2, n + 1, true)):
                if sel.any():
                    sh, gain = W.locate(pic[sel], th)
                    cd, _, _ = centre(pic[sel], th)
                    out[str(n)][exam.thing_kinds[kd]].update(read_held=float(((gain > 0) & (np.hypot(sh[:, 0], sh[:, 1]) <= W.HOLD)).mean()),
                                                             centre_held=float(((gain > 0) & (cd <= W.HOLD)).mean()))
    return out


def stay(frames, seen, cut=None):
    """A yardstick without a net: the last frame that was given whole, held still (where the disc was last seen)."""
    whole = seen.all((-2, -1))                                                    # [M, L]
    last = whole.shape[1] - 1 - whole[:, ::-1].argmax(1)
    f = frames[np.arange(len(frames)), last]
    return dict(pair=f, mean=f.astype(np.float32), move=None)

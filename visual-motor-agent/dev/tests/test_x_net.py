"""Task 00164: an X-shaped net, a frame and a movement image through one shared layer (x_net.py; PyTorch, small and on
the CPU here).

A feeding reads only what it is given (with the frame alone nothing of a movement image can reach the code, and the
other way round); the hands paint from the code alone; the movement image is vm-00150's; a batch holds the ticks asked
for and, with ahead 1, the next tick's pictures, and the life never reads a tick it has not lived; the way a painted
movement image tells is read right where the answer is known (the true image, the image of the thing come from the
other side, half of each, an empty one), and that other image is painted as the world paints; the restoring's numbers are right for a model that paints the
truth; a net that predicts dreams through wm_measures and leaves what it carries as it is."""
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)

import dream_cnn as C  # noqa: E402
import wm_measures as W  # noqa: E402
import x_net as X  # noqa: E402

SMALL = dict(width=8, code=8, batch=3)
DISCS = os.path.join(DEV, "configs", "W1_discs.json")
COURT = os.path.join(DEV, "configs", "W1_breakout.json")


def net(seed=0, **more):
    torch.manual_seed(seed)
    return X.Model(dict(SMALL, **more)).eval()


def pictures(n, seed=0, S=64):
    g = torch.Generator().manual_seed(seed)
    return torch.rand((n, S, S), generator=g), torch.rand((n, S, S), generator=g) * 2 - 1


def test_a_feeding_reads_only_what_it_is_given():
    m = net()
    f, mv = pictures(2, 1)
    f2, mv2 = pictures(2, 2)
    with torch.no_grad():
        a = m(f, mv, "frame")
        for other in (mv2, None):                                           # the movement image is not read at all
            b = m(f, other, "frame")
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        a = m(f, mv, "move")
        for other in (f2, None):                                            # nor the frame
            b = m(other, mv, "move")
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        both = m(f, mv, "both")
        assert not torch.equal(both[0], m(f2, mv, "both")[0]) and not torch.equal(both[0], m(f, mv2, "both")[0])
        assert not torch.equal(both[1], m(f, mv, "frame")[1]) and not torch.equal(both[1], m(f, mv, "move")[1])
    with pytest.raises(ValueError):
        m(f, mv, "neither")
    with torch.no_grad():                                                   # several feedings in one pass: each as it is alone
        z = m.codes(f, mv, ["move", "both", "frame"])
        for i, feed in enumerate(("move", "both", "frame")):
            assert torch.allclose(z[2 * i:2 * i + 2], m.code(f, mv, feed), atol=1e-6)
        assert torch.equal(m.codes(f, None, ["frame"]), m.code(f, mv2, "frame"))


def test_the_hands_paint_from_the_code_alone():
    m = net()
    f, mv = pictures(3, 3)
    with torch.no_grad():
        for feed in X.FEEDS:
            z = m.code(f, mv, feed)
            assert z.shape == (3, 8, 8, 8) and float(z.abs().max()) <= 1.0
            fl, ml = m.paint(z)
            out = m(f, mv, feed)
            assert torch.equal(fl, out[0]) and torch.equal(ml, out[1])
            assert fl.shape == (3, 32, 64, 64) and ml.shape == (3, 33, 64, 64)   # an odd number of bins for the movement image
        pf, pm = m.pictures(f, mv, "both")
        assert pf.shape == (3, 64, 64) and float(pf.min()) >= 0 and float(pf.max()) <= 1
        assert float(pm.min()) >= -1 and float(pm.max()) <= 1


def test_the_movement_image_is_the_frame_less_a_fading_average():
    rng = np.random.default_rng(0)
    fr = rng.integers(0, 256, (2, 12, 16, 16), dtype=np.uint8)
    fade = 0.8
    mv = X.moves_of(fr, fade)
    v = fr.astype(np.float64) / 255.0
    avg = v[:, 0].copy()                                                    # A(1) = I(1)
    assert np.all(mv[:, 0] == 0)
    for t in range(1, 12):
        assert np.allclose(mv[:, t], v[:, t] - avg, atol=1e-5)              # M(t) = I(t) - A(t - 1)
        avg = fade * avg + (1 - fade) * v[:, t]
    # the same step as the life's and as dream_cnn's
    cm = C.Model(dict(window=1, extra=0, sees=1, tok=0.0, move_img=1, fade=fade, width=8, size=16))
    f_prev = m_prev = pics = None
    for t in range(12):
        f = torch.from_numpy(fr[:, t]).float() / 255.0
        m = X.trail(f_prev, m_prev, f, fade, first=t == 0)
        pics = cm.join(cm.window(2)[0] if pics is None else pics, f, first=t == 0)
        assert torch.allclose(m, torch.from_numpy(mv[:, t]), atol=1e-5) and torch.allclose(m, pics[:, 0], atol=1e-6)
        f_prev, m_prev = f, m
    assert np.allclose(X.moves_of(fr, 0.0)[:, 5], v[:, 5] - v[:, 4], atol=1e-6)   # fade 0: the difference of two frames


def test_a_batch_holds_the_ticks_asked_for_and_the_pictures_ahead():
    N, S = 10, 4
    frames = torch.stack([torch.full((S, S), i + 1, dtype=torch.uint8) for i in range(N)])      # place i holds tick i + 1
    moves = torch.stack([torch.full((S, S), (i + 1) / 100.0) for i in range(N)]).to(torch.float16)
    ticks = torch.tensor([7, 1, 3])
    fi, mi, ft, mt = X.batch_of(frames, moves, ticks, 0)
    assert fi[:, 0, 0].mul(255).round().tolist() == [7, 1, 3] and ft[:, 0, 0].tolist() == [7, 1, 3]
    assert np.allclose(mi[:, 0, 0], [0.07, 0.01, 0.03], atol=1e-3) and np.allclose(mt[:, 0, 0], [0.07, 0.01, 0.03], atol=1e-3)
    fi, mi, ft, mt = X.batch_of(frames, moves, ticks, 1)
    assert fi[:, 0, 0].mul(255).round().tolist() == [7, 1, 3] and ft[:, 0, 0].tolist() == [8, 2, 4]   # the next tick's pictures
    assert np.allclose(mi[:, 0, 0], [0.07, 0.01, 0.03], atol=1e-3) and np.allclose(mt[:, 0, 0], [0.08, 0.02, 0.04], atol=1e-3)
    assert ft.dtype == torch.uint8 and fi.dtype == torch.float32 and mt.dtype == torch.float32


def disc_moves(cx, cy, step, S=64, rad=6.0, ticks=12, fade=0.8):
    """The movement image of a bright disc that has come to (cx, cy) in steps of `step` px along x, on a torus."""
    px = np.arange(S) + 0.5
    fr = np.zeros((1, ticks, S, S), np.uint8)
    for t in range(ticks):
        x = cx - step * (ticks - 1 - t)
        dx = (px[None, :] - x + S / 2.0) % S - S / 2.0
        fr[0, t] = np.where(dx ** 2 + (px[:, None] - cy) ** 2 <= rad ** 2, 200, 20)
    return X.moves_of(fr, fade)[0, -1]


def test_the_two_ways_where_the_answer_is_known():
    c = np.array([[30.5, 20.5]])
    right, left = disc_moves(30.5, 20.5, 2)[None], disc_moves(30.5, 20.5, -2)[None]   # the disc come from the left, and from the right
    reach = np.array([6.0 + 8.0])
    one = lambda got: X.shares(X.two_ways(right, left, got, c, reach, True))   # noqa: E731
    for got, a, b in ((right, 1.0, 0.0), (left, 0.0, 1.0), ((right + left) / 2.0, 0.5, 0.5), (np.zeros_like(right), 0.0, 0.0),
                      (0.7 * right - 0.2 * left, 0.7, -0.2)):
        r = one(got)
        assert np.allclose((r["true"], r["other"], r["way"], r["where"]), (a, b, a - b, a + b), atol=1e-9)
    assert 0.0 < one(right)["alike"] < 0.9                                  # the two ways' images share where the disc is, and differ
    assert all(np.isnan(v) for v in X.shares(X.two_ways(right, right, right, c, reach, True)).values())   # no other way to tell from
    far = X.two_ways(right, left, right, np.array([[60.5, 50.5]]), reach, True)
    assert far["tt"][0] == 0.0                                              # only the pixels near the thing are read (the disc is far from there)
    # the sums add over things: two things as one batch, or one after the other
    both = X.two_ways(np.concatenate([right, left]), np.concatenate([left, right]), np.concatenate([right, right]), np.concatenate([c, c]),
                      np.concatenate([reach, reach]), True)
    r = X.shares(both)
    assert np.allclose((r["true"], r["other"]), (0.5, 0.5))                 # one painted the right way and one the wrong way: no way on the whole


@pytest.mark.parametrize("config", [DISCS, COURT])
def test_the_other_way_is_painted_as_the_world_paints(config):
    """With the sign turned every thing is put where it was: the true movement image must come back, which checks the
    painting, the fading weights and the ticks against the world's own frames, for the same tick's image and for the
    next tick's (the path turned about the place in the frame given). The court's exam is large enough to hold a ball
    lying over the paddle (found by the code's independent reader: the paddle was painted over it). The other way's
    image differs from the true one in a part of the frame; in the disc world a picture that is half of each reads no way."""
    env = json.load(open(config))["env"]
    court = env["kind"] == "breakout"
    exam = W.Exam(env, seed=3003 if court else 5, copies=16 if court else 2, ticks=700 if court else 420, starts=(80, 160))
    moves = X.moves_of(exam.frames, 0.8)
    s = np.arange(80, exam.T - 3, 3)
    e, t = np.repeat(np.arange(exam.E), len(s)), np.tile(s, exam.E)
    true = moves[e, t]
    if court:                                                               # the case the first form of the painting got wrong is in the exam
        ball, pad = exam.things(e, t)
        assert (ball["shape"] & pad["shape"]).any()
    for given in (t, t - 1):
        back, _ = X.other_ways(exam, moves, e, given, t, 0.8, sign=-1.0)
        assert np.abs(back - true[None]).max() < 1e-4                       # where it was: the true image again, for every thing
    other, inside = X.other_ways(exam, moves, e, t, t, 0.8)
    d = np.abs(other - true[None])
    changed = (d > 0.02).reshape(d.shape[0], d.shape[1], -1).sum(2)         # by 5 grey levels or more
    assert (changed.max(1) > 0).all() and changed.max() < 64 * 64 // 2      # another image, in a part of the frame
    ahead, _ = X.other_ways(exam, moves, e, t - 1, t, 0.8)
    assert np.abs(ahead - other).max() > 0.05                               # turned about another place: another image
    if not court:
        assert inside.all()
        cen, reach, size, ok, kinds = X.centres(exam, e, t)
        j = kinds.index("food")
        r = X.shares(X.two_ways(true, other[j], (true + other[j]) / 2.0, cen[j], reach[j], True))
        assert np.allclose((r["true"], r["other"]), (0.5, 0.5)) and 0.0 < r["alike"] < 0.95
        # a disc's other way is its path turned half round: put at half the turn it would stand still, which it does not
        half = X.other_ways(exam, moves, e, t, t, 0.8, sign=0.0)[0]
        assert np.abs(half - other).max() > 0.05 and np.abs(half - true[None]).max() > 0.05
    else:
        assert not inside.all() and inside[1].any()                         # a path turned round may leave the court


def test_the_way_is_read_on_the_torus():
    """A disc that lies across the frame's edge is read whole (the reader's find: without the torus half of it was cut)."""
    mid, edge = disc_moves(30.5, 20.5, 2)[None], disc_moves(0.5, 20.5, 2)[None]
    mid_o, edge_o = disc_moves(30.5, 20.5, -2)[None], disc_moves(0.5, 20.5, -2)[None]
    reach = np.array([14.0])
    a = X.two_ways(mid, mid_o, mid, np.array([[30.5, 20.5]]), reach, True)
    b = X.two_ways(edge, edge_o, edge, np.array([[0.5, 20.5]]), reach, True)
    cut = X.two_ways(edge, edge_o, edge, np.array([[0.5, 20.5]]), reach, False)
    assert np.allclose([a[k][0] for k in ("tt", "to", "oo")], [b[k][0] for k in ("tt", "to", "oo")])
    assert cut["tt"][0] < 0.8 * b["tt"][0]


class Truth:
    """A model that paints what it is given (ahead 0: the truth), turned by `sign` and `empty`."""
    ahead, fade = 0, 0.8

    def __init__(self, sign=1.0, empty=None):
        self.sign, self.empty = sign, empty

    def pictures(self, frame, move, feed="both", decode="pair"):
        if self.empty is not None:
            return self.empty.expand_as(frame), torch.zeros_like(move)
        return frame, self.sign * move


class Next:
    """A model of the next tick (ahead 1). truth: it looks the next tick's pictures up (restore asks for the exam's
    ticks in their order, every feeding and decoding from the first on); otherwise it predicts nothing: the frame it is
    given as the next frame, and for the movement image the one it is given (again) or one made of the frame alone."""
    ahead, fade = 1, 0.8

    def __init__(self, exam=None, every=5, how="truth"):
        self.how, self.at = how, 0
        if exam is not None:
            s = np.arange(exam.first, exam.T - 3, every)
            e, s = np.repeat(np.arange(exam.E), len(s)), np.tile(s, exam.E)
            self.f, self.m = exam.frames[e, s + 1], X.moves_of(exam.frames, 0.8)[e, s + 1]

    def pictures(self, frame, move, feed="both", decode="pair"):
        if self.how == "again":
            return frame, move
        if self.how == "blind":
            return frame, no_way(frame)
        i, n = self.at, len(frame)
        self.at = (i + n) % len(self.f)
        return torch.from_numpy(self.f[i:i + n]).float() / 255.0, torch.from_numpy(self.m[i:i + n])


class Blind(Truth):
    """A model whose movement image is made of the frame it is given alone: no way can be in it."""

    def pictures(self, frame, move, feed="both", decode="pair"):
        return frame, no_way(frame)


def no_way(frame):
    """A picture like a movement image made of one frame alone: the frame less its blur (9 x 9)."""
    f = frame[:, None]
    return (f - torch.nn.functional.avg_pool2d(torch.nn.functional.pad(f, (4, 4, 4, 4), mode="replicate"), 9, 1))[:, 0]


@pytest.mark.parametrize("config", [DISCS, COURT])
def test_a_picture_with_no_way_in_it_reads_no_way(config):
    """The measure's zero, at the same tick and at the next (the reader's find: at the next tick the first form had
    none: a thing painted where the frame given has it read as the wrong way). And its one, at the next tick."""
    env = json.load(open(config))["env"]
    exam = W.Exam(env, seed=3002, copies=8, ticks=700, starts=(80, 160))
    slack = 0.05 if exam.kind == "watch" else 0.1                           # the court's ball is 4 pixels, and few are read
    for model in (Blind(), Next(how="blind")):
        res, arrays = X.restore(model, exam, every=5, device="cpu")
        for kind, p in res["both"]["mean"]["parts"].items():
            assert p["n"] > 50 and abs(p["way"]) < slack, (model.ahead, kind, p)
            assert exam.kind != "watch" or p["where"] > 0.2                # in the disc world such a picture does say where the thing is
    res, arrays = X.restore(Next(exam), exam, every=5, device="cpu")
    for feed in X.FEEDS:
        q = res[feed]["mean"]
        assert q["frame"]["skill"] == pytest.approx(1.0) and q["frame"]["skill_copy"] == pytest.approx(1.0) and q["move"]["skill"] == pytest.approx(1.0, abs=1e-6)
        assert all(th["held"] == 1.0 for th in res[feed]["pair"]["things"].values())
        assert all(p["way"] == pytest.approx(1.0, abs=1e-6) and p["where"] == pytest.approx(1.0, abs=1e-6) for p in q["parts"].values())
    # a net that predicts nothing: the frame given is no better than copying, and holds nearly every thing within 2 px all the same
    again = X.restore(Next(how="again"), exam, every=5, device="cpu")[0]
    assert again["both"]["pair"]["frame"]["skill_copy"] == pytest.approx(0.0, abs=1e-9)
    given = again["floors"]["given"]
    assert all(given["things"][k][x] == again["both"]["pair"]["things"][k][x] for k in given["things"] for x in ("n", "held", "lost", "held_moving"))
    assert min(th["held"] for th in given["things"].values()) > 0.7
    assert all(given["parts"][k]["way"] == pytest.approx(again["both"]["mean"]["parts"][k]["way"]) for k in given["parts"])
    # what is read for the way: nothing that has stood still, nothing with another thing in its image, no path turned through a wall
    read, e, s = arrays["read"], arrays["e"], arrays["s"]
    cen, reach, size, _, kinds = X.centres(exam, e, s)
    moves = X.moves_of(exam.frames, 0.8)
    inside = np.concatenate([X.other_ways(exam, moves, e[i:i + 512], s[i:i + 512], s[i:i + 512] + 1, 0.8)[1] for i in range(0, len(e), 512)], 1)
    assert not (read & ~inside).any()
    left = 0
    for j in range(len(kinds)):
        way = sum(exam.apart(exam.positions(e, s - b)[0][j], exam.positions(e, s - b - 1)[0][j]) for b in range(X.REST_TICKS))
        assert (way[read[j]] >= X.REST_PX).all()
        for k in range(len(kinds)):
            if k != j:
                near = exam.apart(cen[j], cen[k]) < reach[j] + size[k]
                there = exam.positions(e, s)[1][k] if exam.kind == "watch" else np.array([th["ok"] for th in exam.things(e, s)])[k]
                assert not (read[j] & near & there).any()
                left += int((near & there).sum())
    assert left > 0 and (exam.kind == "watch" or not inside.all())           # the exam holds such cases, so the rules were needed


@pytest.mark.parametrize("config", [DISCS, COURT])
def test_the_restoring_is_read_right_for_a_model_that_paints_the_truth(config):
    env = json.load(open(config))["env"]
    exam = W.Exam(env, seed=5, copies=2, ticks=420, starts=(80, 160))
    res, arrays = X.restore(Truth(), exam, every=5, device="cpu")
    assert res["ticks"] == 2 * len(range(80, 418, 5)) and set(X.FEEDS) <= set(res)
    for feed in X.FEEDS:
        for decode in ("pair", "mean"):
            q = res[feed][decode]
            assert q["frame"]["skill"] == pytest.approx(1.0) and q["move"]["skill"] == pytest.approx(1.0, abs=1e-6)
            for kind, th in q["things"].items():
                assert th["n"] > 0 and th["held"] == 1.0 and th["lost"] == 0.0
                assert th["n_still"] + th["n_moving"] == th["n"]
            for kind, p in q["parts"].items():
                if p["n"]:
                    assert p["where"] == pytest.approx(1.0) and p["way"] == pytest.approx(1.0)
    if exam.kind == "watch":
        assert all(res["both"]["pair"]["parts"][k]["n"] > 20 for k in ("food", "poison"))
        assert all(res["both"]["pair"]["things"][k]["n_still"] == 0 for k in ("food", "poison"))     # a disc never stands
        assert all(-1.0 < res["both"]["pair"]["parts"][k]["alike"] < 0.95 for k in ("food", "poison"))   # the other way's image is another
    else:
        assert res["both"]["pair"]["things"]["paddle"]["n_still"] > 0                                    # the paddle does
    turned = X.restore(Truth(sign=-1.0), exam, every=5, device="cpu")[0]["both"]["pair"]
    assert turned["move"]["skill"] == pytest.approx(-3.0, abs=1e-5)
    assert all(p["way"] == pytest.approx(-1.0) and p["where"] == pytest.approx(-1.0) for p in turned["parts"].values() if p["n"])
    empty = X.restore(Truth(empty=torch.from_numpy(exam.mean / 255.0)), exam, every=5, device="cpu")[0]["both"]["pair"]
    assert empty["frame"]["skill"] == pytest.approx(0.0, abs=0.02) and empty["move"]["skill"] == pytest.approx(0.0, abs=1e-6)
    assert all(p["way"] == pytest.approx(0.0, abs=1e-9) and p["where"] == pytest.approx(0.0, abs=1e-9) for p in empty["parts"].values() if p["n"])
    assert arrays["both_pair_dist"].shape == arrays["ok"].shape and arrays["read"].any()


def test_a_short_life_its_files_and_its_score(tmp_path, monkeypatch):
    asked = []
    plain = X.batch_of

    def watched(frames, moves, ticks, ahead):
        out = plain(frames, moves, ticks, ahead)
        i = ticks.long() - 1 + ahead
        asked.append((int(ticks.max()), ahead, bool((frames[i].amax((1, 2)) > 0).all())))   # a place not yet lived is all 0
        return out

    monkeypatch.setattr(X, "batch_of", watched)
    out = str(tmp_path / "x")
    m = X.life(DISCS, 1, out, steps=60, device="cpu", log_every=20, save_every=30, **SMALL)
    assert all(lived for _, _, lived in asked) and max(t for t, _, _ in asked) == 60
    info = json.load(open(os.path.join(out, "info.json")))
    assert info["kind"] == "xnet" and info["config"]["model"]["feeds"] == list(X.FEEDS) and info["config"]["model"]["pad"] == "circular"
    rows = [json.loads(line) for line in open(os.path.join(out, "metrics.jsonl"))]
    assert [r["step"] for r in rows] == [20, 40, 60]
    assert all(np.isfinite(r[k + "_" + f]) for r in rows for f in X.FEEDS for k in ("frame", "move")) and rows[-1]["still"] > 0
    for name in ("ckpt_00000000.pt", "ckpt_00000030.pt", "ckpt_00000060.pt", "ckpt_final.pt"):
        assert os.path.exists(os.path.join(out, name))
    again = X.load(os.path.join(out, "ckpt_final.pt"))
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), again.state_dict().values()))
    exam = W.Exam(info["config"]["env"], seed=5, copies=2, ticks=160, starts=(80, 120))
    keep = str(tmp_path / "kept")
    res = X.score(out, exam=exam, every=10, device="cpu", keep=keep)
    assert len(os.listdir(keep)) == 1                                       # the exam's other-way images, kept
    again_ = X.score(out, exam=exam, every=10, device="cpu", keep=keep, out_dir=str(tmp_path / "second"))
    plain_ = X.score(out, exam=exam, every=10, device="cpu", out_dir=str(tmp_path / "third"))
    for f in X.FEEDS:                                                       # read from the kept images or made anew: the same numbers
        assert again_[f]["mean"]["parts"] == res[f]["mean"]["parts"] == plain_[f]["mean"]["parts"]
    assert len(os.listdir(keep)) == 1
    X.restore(Next(exam, every=10), exam, every=10, device="cpu", keep=keep)
    assert len(os.listdir(keep)) == 2                                       # the next tick's images are others, kept apart
    with pytest.raises(ValueError):
        X.score(out, which="home", exam_seed=3001, device="cpu")           # another seed's worlds are no home set
    with pytest.raises(ValueError):
        X.score(out, step=30, which="lived", device="cpu")                  # an earlier checkpoint has not lived the life's last ticks
    with pytest.raises(ValueError):
        X.score(out, which="lived", lived_from=0, device="cpu")             # a stretch of the life's ticks must lie inside the life (this one is 60 ticks long)
    assert os.path.exists(os.path.join(out, "wm", "step_00000060_restore_work.json"))
    assert res["step"] == 60 and res["feeds"] == list(X.FEEDS) and res["exam_seed"] == 5
    assert all(np.isfinite(res[f][d]["frame"]["skill"]) and np.isfinite(res[f][d]["move"]["skill"]) for f in X.FEEDS for d in ("pair", "mean"))
    with pytest.raises(ValueError):
        X.score(out, exam_seed=W.FINAL_SEED, device="cpu")                  # the final set stays unopened: refused before any world is made


def test_one_seed_one_birth_whatever_is_fed_and_the_next_tick(tmp_path, monkeypatch):
    asked = []
    plain = X.batch_of

    def watched(frames, moves, ticks, ahead):
        i = ticks.long() - 1 + ahead
        asked.append((ahead, bool((frames[i].amax((1, 2)) > 0).all())))
        return plain(frames, moves, ticks, ahead)

    monkeypatch.setattr(X, "batch_of", watched)
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    X.life(COURT, 2, a, steps=12, device="cpu", feeds=["frame"], **SMALL)
    X.life(COURT, 2, b, steps=12, device="cpu", ahead=1, **SMALL)
    assert all(lived for _, lived in asked) and {ah for ah, _ in asked} == {0, 1}     # with ahead 1 too no tick is read before it is lived
    wa, wb = (torch.load(os.path.join(p, "ckpt_00000000.pt"))["state"] for p in (a, b))
    assert all(torch.equal(wa[k], wb[k]) for k in wa)                        # the arms of one seed are born with the same weights
    ea, eb = (X.load(os.path.join(p, "ckpt_final.pt")) for p in (a, b))
    assert ea.cfg["pad"] == "zeros" and ea.cfg["feeds"] == ["frame"] and eb.ahead == 1
    sa, sb = ea.state_dict(), eb.state_dict()
    assert all(torch.equal(sa[k], wa[k]) for k in sa if k.startswith("eye_m."))       # an eye that is never fed never learns
    assert any(not torch.equal(sb[k], wb[k]) for k in sb if k.startswith("eye_m."))


@pytest.mark.parametrize("config, feeds, ahead", [(DISCS, ["both", "frame", "move"], 0), (COURT, ["frame"], 0), (DISCS, ["move"], 0),
                                                  (COURT, ["both"], 0), (COURT, ["both", "frame", "move"], 1)])
def test_the_lifes_loop_from_outside(tmp_path, config, feeds, ahead):
    """With a checkpoint and a log row at every tick: the logged loss of tick n is the sum, over the feedings the life
    is taught and no others, of the frame's and the movement image's cross-entropies on the batch drawn again from the
    seed (the newest tick and ticks of the life so far, never one not yet lived; with ahead 1 the next tick's
    pictures), by the weights before tick n's step; the logged errors are those weights' pictures of the newest tick,
    each under its own feeding's name; and the movement images the life keeps are the trail with its fading."""
    out, N, B, seed, fade = str(tmp_path / "l"), 12, 3, 3, 0.8
    env = json.load(open(config))["env"]
    X.life(dict(env=env), seed, out, steps=N, device="cpu", log_every=1, save_every=1, feeds=feeds, ahead=ahead, width=8, code=8, batch=B, fade=fade)
    rows = [json.loads(line) for line in open(os.path.join(out, "metrics.jsonl"))]
    from world import make_config, make_world
    w = make_world(1, make_config(env, auto_reset=True), seed=seed)
    fr = [w.observe()["image"][0, ..., 0]] + [w.step(np.zeros((1, 3)))[0]["image"][0, ..., 0] for _ in range(N - 1)]
    fr = np.stack(fr)
    mv = X.moves_of(fr[None], fade)[0]
    assert np.abs(mv - X.moves_of(fr[None], 0.0)[0]).max() > 0.01           # the fading matters in these frames
    mv = mv.astype(np.float16).astype(np.float32)                           # as the life keeps them
    gen = torch.Generator().manual_seed(seed)
    seen = 0
    for n in range(1, N + 1):
        newest = n - ahead
        if newest < 1:
            continue
        ticks = torch.cat([torch.tensor([newest]), torch.randint(1, newest + 1, (B - 1,), generator=gen)]).numpy()
        assert (ticks + ahead <= n).all()
        m = X.load(os.path.join(out, "ckpt_%08d.pt" % (n - 1)))             # the weights before tick n's step
        fi, mi = torch.from_numpy(fr[ticks - 1]).float() / 255.0, torch.from_numpy(mv[ticks - 1])
        ft, mt = torch.from_numpy(fr[ticks - 1 + ahead]), torch.from_numpy(mv[ticks - 1 + ahead])
        with torch.no_grad():
            parts = {fd: m(fi, mi, fd) for fd in X.FEEDS}
            loss = {fd: float(C.two_hot_loss(fl, ft).mean() + C.two_hot_values_loss(ml, (mt + 1) / 2).mean()) for fd, (fl, ml) in parts.items()}
            assert rows[n - 1]["loss"] == pytest.approx(sum(loss[fd] for fd in feeds), rel=1e-4)
            if len(feeds) < 3:                                              # and of no other set of feedings
                assert abs(rows[n - 1]["loss"] - sum(loss.values())) > 1e-3
            errs = {}
            for fd in X.FEEDS:
                pf, pm = m.pictures(fi[:1], mi[:1], fd, "pair")
                errs[fd] = (float(((C.to_u8(pf[0]).double() - ft[0].double()) ** 2).sum()), float((((pm[0] - mt[0]) * 255.0).double() ** 2).sum()))
                assert rows[n - 1]["frame_" + fd] == pytest.approx(errs[fd][0], rel=2e-3, abs=2.0)
                assert rows[n - 1]["move_" + fd] == pytest.approx(errs[fd][1], rel=2e-3, abs=2.0)
            seen += abs(errs["frame"][1] - errs["move"][1]) > 50.0          # the feedings' pictures differ: a swapped name would show
            after = X.load(os.path.join(out, "ckpt_%08d.pt" % n))           # the weights after the step give other pictures
            if n > 2:
                pf2, pm2 = after.pictures(fi[:1], mi[:1], feeds[0], "pair")
                assert abs(float((((pm2[0] - mt[0]) * 255.0).double() ** 2).sum()) - rows[n - 1]["move_" + feeds[0]]) > 1.0
    assert seen >= 3


def test_settings_that_cannot_be_are_refused(tmp_path):
    for bad in (dict(feeds=[]), dict(feeds=["frame", "frame"]), dict(feeds=["both", "neither"]), dict(ahead=2), dict(fade=1.0),
                dict(batch=0), dict(move_w=0.0)):
        with pytest.raises(ValueError):
            X.life(DISCS, 1, str(tmp_path / "bad"), steps=20, device="cpu", **dict(SMALL, **bad))
    with pytest.raises(ValueError):
        X.life(DISCS, 1, str(tmp_path / "bad"), steps=20, device="cpu", save_every=0, **SMALL)
    with pytest.raises(ValueError):
        X.Model(dict(SMALL, cells=6))                                       # 64 is not 6 times a power of two


def test_a_net_that_predicts_dreams_and_leaves_what_it_carries(tmp_path):
    out = str(tmp_path / "p")
    X.life(DISCS, 1, out, steps=40, device="cpu", ahead=1, **SMALL)
    info = json.load(open(os.path.join(out, "info.json")))
    exam = W.Exam(info["config"]["env"], seed=5, copies=2, ticks=120, starts=(70, 80))
    w = X.Watcher(out, device="cpu")
    w.reset(2)
    for t in range(20):
        w.observe(exam.frames[:, t], exam.body[:, t], None)
    assert torch.allclose(w.m, torch.from_numpy(X.moves_of(exam.frames[:, :20], 0.8)[:, -1]), atol=1e-5)   # the pair as the life makes it
    f0, m0 = w.f.clone(), w.m.clone()
    d1, b1 = w.dream(5)
    d2, _ = w.dream(5)
    assert d1.shape == (2, 5, 64, 64) and d1.dtype == np.uint8 and b1.shape == (2, 5, 2)
    assert np.array_equal(d1, d2) and torch.equal(w.f, f0) and torch.equal(w.m, m0)
    assert w.dream(3, frames=False)[0] is None
    # the dream's first frame is the net's picture of the next tick; the second is made from the first and the trail computed from it
    with torch.no_grad():
        p1 = C.to_u8(w.model.pictures(f0, m0, "both")[0])
        n1 = p1.float() / 255.0
        p2 = C.to_u8(w.model.pictures(n1, X.trail(f0, m0, n1, 0.8), "both")[0])
    assert np.array_equal(d1[:, 0], p1.numpy()) and np.array_equal(d1[:, 1], p2.numpy())
    only = X.Watcher(out, device="cpu", feed="move")
    only.reset(2)
    for t in range(20):
        only.observe(exam.frames[:, t], exam.body[:, t], None)
    assert not np.array_equal(only.dream(2)[0], d1[:, :2])
    res = X.dream_score(out, parts=("regular",), device="cpu", horizon=8, exam=exam)
    assert np.isfinite(res["regular"]["next"]["skill"])
    same = str(tmp_path / "s")
    X.life(DISCS, 1, same, steps=12, device="cpu", **SMALL)
    with pytest.raises(ValueError):
        X.Watcher(same, device="cpu")                                       # a net that paints the same tick has no dream
    with pytest.raises(ValueError):
        X.dream_score(out, which="final", device="cpu")                     # the final set stays unopened

"""Task 00166 (vm-00153): variety in the watched disc world.

- env.renew = N: every N ticks one disc is replaced, in turn, by a new one of its kind (a new radius, place and
  heading); the others go on as they were; nothing overlaps; the speeds are the kinds'.
- With renew 0 the world is bit for bit the one committed before the option (a fingerprint).
- The replacements are the seed's: the same seed gives the same world, a state restores it, a copy goes on alike.
- wm_measures.Exam: an exam's discs stay. The working exam of a world with variety is the exam of the world without,
  and a home set records the discs the world has after the skipped ticks.
- The lives take the option (dream_cnn.py's env_set; lifetime.py's --set env.renew, with a GPU).
"""
import copy
import hashlib
import json
import os
import sys

import numpy as np
import pytest

DEV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, DEV)

import wm_measures as W  # noqa: E402
from world import make_config, make_world  # noqa: E402
from world.circle_world import wrap_delta  # noqa: E402
from world.watch_world import WatchConfig, WatchWorld  # noqa: E402

ENV = json.load(open(os.path.join(DEV, "configs", "W1_discs.json")))["env"]


def watch(n=1, seed=0, **kw):
    return make_world(n, make_config(dict({"kind": "watch"}, **kw)), seed=seed)


def none(n):
    return np.zeros((n, 3))


def gaps(w):
    """The gap between every two discs' edges, per world (negative: an overlap)."""
    d = wrap_delta(w.pos[:, :, None, :], w.pos[:, None, :, :], float(w.config.size))
    g = np.hypot(d[..., 0], d[..., 1]) - (w.rad[:, :, None] + w.rad[:, None, :])
    i = np.triu_indices(w.rad.shape[1], 1)
    return g[:, i[0], i[1]]


def fingerprint(seed, n=2, ticks=700, **kw):
    w = WatchWorld(n, WatchConfig(**kw), seed=seed)
    h = hashlib.sha256()
    h.update(w.observe()["image"].tobytes())
    for _ in range(ticks):
        o, _, _, info = w.step(none(n))
        for a in (o["image"], info["gt_pos"], info["gt_vel"], info["gt_rad"]):
            h.update(a.tobytes())
    return h.hexdigest()[:16]


def test_without_the_option_the_world_is_the_committed_one():
    """The fingerprints were taken from the file as committed before task 00166 (aeac1d2)."""
    assert fingerprint(0) == "dc1645f765991c58"
    assert fingerprint(1) == "331eac0d423d4bde"
    assert fingerprint(1001, n=3) == "4092df7e13ab2ff9"
    assert fingerprint(2, slow=4.0) == "e93683233829b4a8"
    assert fingerprint(5, foods=2, poisons=4, food_radius=[6, 8]) == "df4a87a491948d33"
    assert fingerprint(1, renew=0) == "331eac0d423d4bde"
    assert fingerprint(1, renew=10 ** 9) == "331eac0d423d4bde"       # an option that never comes due changes nothing
    assert fingerprint(1, renew=50) != "331eac0d423d4bde"


def test_one_disc_is_replaced_in_turn_and_the_others_go_on():
    n, N = 3, 40
    a, b = watch(n, seed=7), watch(n, seed=7, renew=N)
    k = a.rad.shape[1]
    for t in range(1, N):                                            # up to the first replacement: the same world
        oa, ob = a.step(none(n))[0], b.step(none(n))
        assert np.array_equal(oa["image"], ob[0]["image"]) and not ob[3]["gt_new"].any()
    before = dict(rad=b.rad.copy(), pos=b.pos.copy(), vel=b.vel.copy())
    oa, _, _, ia = a.step(none(n))
    ob, _, _, ib = b.step(none(n))
    assert b.t == N and ib["gt_new"][:, 0].all() and not ib["gt_new"][:, 1:].any()
    # the other discs are where the plain world has them at this tick; disc 0 is another disc
    assert np.array_equal(b.pos[:, 1:], a.pos[:, 1:]) and np.array_equal(b.vel[:, 1:], a.vel[:, 1:])
    assert np.array_equal(b.rad[:, 1:], a.rad[:, 1:]) and np.array_equal(b.rad[:, 1:], before["rad"][:, 1:])
    assert (b.rad[:, 0] != before["rad"][:, 0]).all() and (b.pos[:, 0] != a.pos[:, 0]).any(1).all()
    assert not np.array_equal(oa["image"], ob["image"])
    assert np.array_equal(ib["gt_rad"], b.rad) and np.array_equal(ib["gt_pos"], b.pos)   # the truth given is the new disc's
    turn = [0]
    for t in range(N + 1, 9 * N + 1):                                # then discs 1, 2, 3, 0, ... each at its tick only
        info = b.step(none(n))[3]
        if t % N == 0:
            j = (t // N - 1) % k
            turn.append(j)
            assert info["gt_new"][:, j].all() and info["gt_new"].sum() == n
        else:
            assert not info["gt_new"].any()
    assert turn == [0, 1, 2, 3, 0, 1, 2, 3, 0]
    assert b.renewals.tolist() == [9] * n and b.stats()["wa_renewals"] == 9 * n
    assert "wa_renewals" not in a.stats()


def test_a_new_disc_is_of_its_kind_clear_of_the_others_and_keeps_the_kinds_speed():
    n, N = 4, 5
    w = watch(n, seed=3, renew=N)
    c = w.config
    kind = np.broadcast_to(w.kind, w.rad.shape)
    lo = np.where(kind == 0, c.food_radius[0], c.poison_radius[0])
    hi = np.where(kind == 0, c.food_radius[1], c.poison_radius[1])
    speed = np.where(kind == 0, c.food_speed, c.poison_speed)
    seen = {0: [], 1: []}
    heads = []
    for t in range(1, 2001):
        info = w.step(none(n))[3]
        assert gaps(w).min() >= -1e-6                                # nothing overlaps, ever
        assert np.allclose(np.hypot(w.vel[..., 0], w.vel[..., 1]), speed)
        assert ((w.rad >= lo) & (w.rad <= hi)).all()
        new = info["gt_new"]
        if new.any():
            e, j = np.nonzero(new)
            assert gaps(w)[np.unique(e)].min() >= -1e-6
            for ee, jj in zip(e, j):
                others = np.arange(w.rad.shape[1]) != jj
                d = wrap_delta(w.pos[ee, jj][None], w.pos[ee, others], float(c.size))
                assert (np.hypot(d[:, 0], d[:, 1]) > w.rad[ee, jj] + w.rad[ee, others] + 1.0).all()   # a pixel clear, as at birth
                seen[int(w.kind[jj])].append(float(w.rad[ee, jj]))
                heads.append(float(np.arctan2(w.vel[ee, jj, 1], w.vel[ee, jj, 0])))
    assert np.array_equal(np.broadcast_to(w.kind, w.rad.shape), kind)
    # variety is real: the new radii fill their kind's range, the headings the circle, and nearly every due disc found a place
    food, poison = np.array(seen[0]), np.array(seen[1])
    assert len(food) > 600 and len(poison) > 600 and w.renewals.sum() >= 0.95 * n * (2000 // N)
    assert food.min() < 8.2 and food.max() > 10.8 and abs(food.mean() - 9.5) < 0.15
    assert poison.min() < 5.2 and poison.max() > 7.8 and abs(poison.mean() - 6.5) < 0.15
    heads = np.array(heads)
    assert all(((heads >= a) & (heads < a + np.pi / 2)).mean() > 0.2 for a in (-np.pi, -np.pi / 2, 0.0, np.pi / 2))


def test_a_disc_with_no_clear_place_stays_due_and_is_tried_again(monkeypatch):
    """With one draw a tick in place of RENEW_TRIES many ticks find no clear place: the old disc goes on (nothing
    overlaps, nothing is marked new), stays due, and is replaced at a later tick; every disc that came due is in the
    end either replaced or still waiting."""
    import world.watch_world as M
    monkeypatch.setattr(M, "RENEW_TRIES", 1)
    n, N = 2, 25
    w = watch(n, seed=1, renew=N)
    waited, late = 0, 0
    for t in range(1, 1501):
        rad = w.rad.copy()
        due = w.due.copy()
        info = w.step(none(n))[3]
        assert gaps(w).min() >= -1e-6
        assert not (info["gt_new"] & w.due).any()                    # a replaced disc is no longer due
        assert np.array_equal(w.rad[~info["gt_new"]], rad[~info["gt_new"]])   # only a disc marked new has changed
        waited += int(w.due.sum())
        late += int((info["gt_new"] & due).sum())                    # replaced at a tick after the one it came due at
    assert waited > 50 and late > 10, (waited, late)
    came_due = n * (1500 // N)
    assert int(w.renewals.sum()) + int(w.due.sum()) <= came_due      # a disc due twice while waiting is replaced once
    assert int(w.renewals.sum()) >= came_due - 4 * n                 # and none waits for ever


def test_the_replacements_are_the_seeds_a_state_restores_them_and_stay_ends_them():
    N = 30
    a, b, c = watch(2, seed=11, renew=N), watch(2, seed=11, renew=N), watch(2, seed=12, renew=N)
    for _ in range(95):
        fa, fb = a.step(none(2))[0]["image"], b.step(none(2))[0]["image"]
        assert np.array_equal(fa, fb)
        c.step(none(2))
    assert not np.array_equal(a.rad, c.rad)
    st = a.get_state()
    d = watch(2, seed=99, renew=N)                                   # another world takes the state and goes on as a
    d.set_state(st)
    e = copy.deepcopy(a)                                             # and so does a copy (the exam keeps copies)
    for _ in range(200):
        fa = a.step(none(2))[0]["image"]
        assert np.array_equal(fa, d.step(none(2))[0]["image"]) and np.array_equal(fa, e.step(none(2))[0]["image"])
    assert np.array_equal(a.rad, d.rad) and a.renewals.tolist() == d.renewals.tolist() == [9, 9]
    a.stay()
    rad = a.rad.copy()
    for _ in range(200):
        assert not a.step(none(2))[3]["gt_new"].any()
    assert np.array_equal(a.rad, rad) and a.renewals.tolist() == [9, 9] and not a.due.any()
    old = {k: v for k, v in watch(2, seed=11).get_state().items() if k not in ("renew", "due", "renewals", "rng_new")}
    f = watch(2, seed=5)
    f.set_state(old)                                                 # a state from before the option is still taken


def test_a_slowed_world_replaces_at_the_slowed_speed():
    w = watch(2, seed=4, renew=7, slow=4.0)
    for _ in range(70):
        w.step(none(2))
    sp = np.hypot(w.vel[..., 0], w.vel[..., 1])
    assert np.allclose(sp[:, :2], 1.5 / 4) and np.allclose(sp[:, 2:], 0.75 / 4) and w.renewals.min() >= 9


@pytest.mark.parametrize("bad", [-1, 2.5, True, "x"])
def test_validate(bad):
    with pytest.raises((ValueError, TypeError)):
        make_config(dict({"kind": "watch"}, renew=bad))


def test_validate_takes_whole_numbers():
    assert make_config(dict({"kind": "watch"}, renew=500)).renew == 500
    assert make_config(dict({"kind": "watch"})).renew == 0


# ---------------------------------------------------------------------------------------------- the exam
def test_the_exam_of_a_world_with_variety_is_the_exam_of_the_world_without():
    plain = W.Exam(ENV, seed=W.WORK_SEED, copies=3, ticks=260, starts=(100, 180))
    vary = W.Exam(dict(ENV, renew=40), seed=W.WORK_SEED, copies=3, ticks=260, starts=(100, 180))
    assert plain.renewed == 0 and vary.renewed == 40
    assert np.array_equal(plain.frames, vary.frames) and np.array_equal(plain.rad, vary.rad)
    for name in plain.state:
        assert np.array_equal(plain.state[name], vary.state[name]), name
    assert np.array_equal(plain.mean, vary.mean)


def test_a_home_set_records_the_discs_the_world_has_after_the_skipped_ticks():
    env, skip = dict(ENV, renew=40), 130                             # three replacements in the skipped ticks
    ex = W.Exam(env, seed=5, copies=1, ticks=200, skip=skip, starts=(100, 150))
    w = make_world(1, make_config(env, auto_reset=True), seed=5)
    for _ in range(skip):
        w.step(none(1))
    assert w.renewals[0] == 3
    assert np.array_equal(ex.rad, w.rad) and np.array_equal(ex.state["pos"][:, 0], w.pos)
    assert np.array_equal(ex.frames[:, 0], w.observe()["image"][..., 0])
    born = make_world(1, make_config(env, auto_reset=True), seed=5).rad
    assert (ex.rad[0, :3] != born[0, :3]).all() and ex.rad[0, 3] == born[0, 3]   # discs 0, 1 and 2 are new ones, disc 3 the first
    # no disc changes in the recording: every recorded frame is the exam's discs drawn at their recorded places
    e, t = np.zeros(200, int), np.arange(200)
    for th in ex.things(e, t):
        assert np.array_equal(ex.compose(th), ex.frames[e, t])
    # and the recording is not the world with the renewals going on (that one replaces disc 3 at tick 160)
    for _ in range(40):
        w.step(none(1))
    assert not np.array_equal(w.rad, ex.rad)


# ---------------------------------------------------------------------------------------------- the lives
def test_the_cnns_life_takes_the_option(tmp_path):
    torch = pytest.importorskip("torch")
    import dream_cnn as C
    torch.set_num_threads(2)
    cfg = dict(env=dict(ENV, size=16, food_radius=[2.0, 3.0], poison_radius=[1.5, 2.5], food_speed=0.9, poison_speed=0.5, dots=2))
    out = str(tmp_path / "v")
    C.life(cfg, 1, out, steps=40, device="cpu", log_every=20, save_every=20, pred_record=40, pred_every=1,
           env_set={"renew": 10}, sees=1, tok=0.0, extra=0, window=4, width=8)
    info = json.load(open(os.path.join(out, "info.json")))
    assert info["config"]["env"]["renew"] == 10
    seen = np.load(os.path.join(out, "pred_frames.npz"))["real"]     # the frames the life was given, tick 1 to 40
    w = make_world(1, make_config(dict(cfg["env"], renew=10), auto_reset=True), seed=1)
    p = make_world(1, make_config(cfg["env"], auto_reset=True), seed=1)
    same_as_plain = []
    for t in range(40):
        if t:
            w.step(none(1)), p.step(none(1))
        assert np.array_equal(seen[t], w.observe()["image"][0, ..., 0])
        same_as_plain.append(np.array_equal(seen[t], p.observe()["image"][0, ..., 0]))
    assert all(same_as_plain[:10]) and not all(same_as_plain[10:])   # the plain world up to the first replacement, not after
    assert w.renewals[0] == 3


def test_the_universal_models_life_takes_the_option(tmp_path):
    """lifetime.py --set env.renew: the frames the watching life records are the world's with the replacements."""
    import subprocess
    import cuda_lib
    if not cuda_lib.available():
        pytest.skip("needs libvmcuda.so and a GPU")
    cmd = [sys.executable, "lifetime.py", "--config", "configs/W1_discs.json", "--set", "online.steps=40", "--set", "online.log_every=20",
           "--set", "online.save_every=100000", "--set", "online.frame_record=40", "--set", "env.renew=10", "--seed", "1", "-o", str(tmp_path / "run")]
    r = subprocess.run(cmd, cwd=DEV, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert json.load(open(tmp_path / "run" / "info.json"))["config"]["env"]["renew"] == 10
    f = np.load(tmp_path / "run" / "frames.npy")
    w = make_world(1, make_config(dict(ENV, renew=10), auto_reset=True), seed=1)
    p = make_world(1, make_config(ENV, auto_reset=True), seed=1)
    same = []
    for t in range(40):                                              # the life's record k is the world after k + 1 steps
        w.step(none(1)), p.step(none(1))
        assert np.array_equal(f[t][..., 0], w.observe()["image"][0, ..., 0]), t
        same.append(np.array_equal(f[t][..., 0], p.observe()["image"][0, ..., 0]))
    assert all(same[:9]) and not any(same[9:])                       # the plain world up to the first replacement (world tick 10)
    assert w.renewals[0] == 4


# ---------------------------------------------------------------------------------------------- added after the code's independent reading
def fp_renew(seed, n, ticks, **kw):
    w = WatchWorld(n, WatchConfig(**kw), seed=seed)
    h = hashlib.sha256()
    h.update(w.observe()["image"].tobytes())
    first = None
    for _ in range(ticks):
        o, _, _, info = w.step(none(n))
        for a in (o["image"], info["gt_pos"], info["gt_vel"], info["gt_rad"], info["gt_new"]):
            h.update(np.ascontiguousarray(a).tobytes())
        if first is None and info["gt_new"].any():
            first = float(w.rad[0, 0])
    return h.hexdigest()[:16], round(first, 4)


def test_the_world_with_variety_is_pinned():
    """Fingerprints of the worlds as the lives of vm-00153 ran them (exp_00153/src/watch_world_lives.py): the home sets,
    and any later making of those lives' worlds again, need the replacements' stream to stay as it is. The first new
    radius differs by the seed: the replacements' generator is the seed's."""
    assert fp_renew(1, 1, 2100, renew=500) == ("00858e78161301ee", 8.0593)
    assert fp_renew(2, 1, 2100, renew=500) == ("717f784237feac1a", 9.696)
    assert fp_renew(7, 3, 400, renew=40) == ("baa5c1c07195c868", 8.35)
    assert fp_renew(3, 2, 300, renew=25, slow=4.0) == ("036da8ce99fa399a", 8.0058)


def test_the_exams_switch_falls_after_the_last_skipped_tick():
    """A home set that starts at a tick with a replacement (the experiment's own case: 60,000 = 120 x 500) has the new
    disc; one that starts a tick earlier has the old one, and the replacement never comes in its recording."""
    env = dict(ENV, renew=40)
    w = make_world(1, make_config(env, auto_reset=True), seed=5)
    born = w.rad.copy()
    rad, frame = {}, {}
    for t in range(1, 122):
        w.step(none(1))
        rad[t], frame[t] = w.rad.copy(), w.observe()["image"][..., 0].copy()
    assert rad[119][0, 2] == born[0, 2] and rad[120][0, 2] != born[0, 2]          # disc 2 is replaced at tick 120
    for skip in (119, 120, 121):
        ex = W.Exam(env, seed=5, copies=1, ticks=60, skip=skip, starts=(30,))
        assert np.array_equal(ex.rad, rad[skip]), skip
        assert np.array_equal(ex.frames[:, 0], frame[skip]), skip
        for th in ex.things(np.zeros(60, int), np.arange(60)):                     # and nothing is replaced while it records
            assert np.array_equal(ex.compose(th), ex.frames[0]), skip


def test_a_new_disc_is_placed_anywhere_and_heads_anywhere_and_the_dots_are_left_alone():
    n, N = 6, 4
    w, p = watch(n, seed=9, renew=N), watch(n, seed=9)
    size = float(w.config.size)
    quarter, near_old, cos, differ = np.zeros(4, int), [], [], []
    for t in range(1, 1201):
        old_pos, old_vel = w.pos.copy(), w.vel.copy()
        info = w.step(none(n))[3]
        p.step(none(n))
        assert np.array_equal(w.dot_pos, p.dot_pos) and np.array_equal(w.dot_vel, p.dot_vel) and np.array_equal(w.dot_val, p.dot_val)
        new = info["gt_new"]
        if new.any():
            e, j = np.nonzero(new)
            for ee, jj in zip(e, j):
                x, y = w.pos[ee, jj]
                quarter[int(x >= size / 2) + 2 * int(y >= size / 2)] += 1
                d = wrap_delta(w.pos[ee, jj][None], old_pos[ee, jj][None], size)[0]
                near_old.append(np.hypot(d[0], d[1]) < 2 * w.rad[ee, jj])           # it may stand where the old disc stood
                a, b = old_vel[ee, jj], w.vel[ee, jj]
                cos.append(float(a @ b / (np.hypot(*a) * np.hypot(*b))))
            jj = j[0]
            if (j == jj).all() and len(e) > 1:
                differ.append(len(set(np.round(w.rad[e, jj], 9))) == len(e))       # every copy draws its own radius
    total = quarter.sum()
    assert total > 1500 and (quarter > 0.2 * total).all()                           # no part of the world is left out
    assert 0.1 < np.mean(near_old) < 0.7                                            # the old place is neither sought nor shunned
    cos = np.array(cos)
    assert abs(cos.mean()) < 0.08 and (np.abs(cos) > 0.999).mean() < 0.1            # the old heading is neither kept nor turned round
    assert len(differ) > 100 and all(differ)


def test_two_discs_due_at_once_are_placed_clear_of_each_other():
    w = watch(3, seed=2, renew=10 ** 6)
    for _ in range(30):
        w.step(none(3))
    w.due[:, 0] = w.due[:, 1] = True                                               # as after a wait: two discs due at one tick
    info = w.step(none(3))[3]
    assert info["gt_new"][:, :2].all() and not info["gt_new"][:, 2:].any() and not w.due.any()
    d = wrap_delta(w.pos[:, 0], w.pos[:, 1], float(w.config.size))
    assert (np.hypot(d[:, 0], d[:, 1]) > w.rad[:, 0] + w.rad[:, 1] + 1.0).all()


def test_a_waiting_disc_keeps_the_radius_drawn_for_it(monkeypatch):
    import world.watch_world as M
    monkeypatch.setattr(M, "RENEW_TRIES", 1)
    w = watch(2, seed=1, renew=25)
    kept = 0
    for t in range(1, 1501):
        waiting = w.due & (w.due_rad > 0)                                           # due, tried before, radius drawn
        drawn = w.due_rad.copy()
        info = w.step(none(2))[3]
        late = info["gt_new"] & waiting
        assert np.array_equal(w.rad[late], drawn[late])                             # placed at last with the radius it waited with
        still = w.due & waiting
        assert np.array_equal(w.due_rad[still], drawn[still])                       # and while it waits the radius is not drawn again
        assert (w.due_rad[~w.due] == 0).all()
        kept += int(late.sum())
    assert kept > 10


def test_a_state_taken_after_stay_restores_a_world_that_stays():
    a = watch(1, seed=11, renew=30)
    for _ in range(95):
        a.step(none(1))
    a.stay()
    b = watch(1, seed=3, renew=30)
    b.set_state(a.get_state())
    assert b.renew == 0 and not b.due.any() and not b.due_rad.any()
    for _ in range(100):
        assert not b.step(none(1))[3]["gt_new"].any()
        a.step(none(1))
    assert np.array_equal(a.rad, b.rad) and np.array_equal(a.pos, b.pos)


def test_tools_that_make_lived_ticks_again_refuse_a_world_with_variety():
    W.not_renewed(ENV, "a tool")                                                    # a plain world passes
    W.not_renewed(dict(ENV, renew=0), "a tool")
    with pytest.raises(ValueError, match="variety"):
        W.not_renewed(dict(ENV, renew=500), "a tool")


def test_a_home_set_of_a_life_with_variety_starts_at_the_checkpoints_last_frame():
    plain = dict(seed=1, config=dict(env=dict(ENV), online=dict(steps=60000)))
    vary = dict(seed=1, config=dict(env=dict(ENV, renew=500), online=dict(steps=60000)))
    assert W.home_skip(plain) == W.home_skip(plain, None, 35000) == 60000           # a plain life: after its last tick, at any checkpoint
    assert W.home_skip(vary, None, 35000) == 34999 and W.home_skip(vary, None, 60000) == 59999
    assert W.home_skip(vary) == 60000 and W.home_skip(vary, 70000, 35000) == 70000  # a start asked for is kept

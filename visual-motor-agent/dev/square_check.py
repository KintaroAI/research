"""Task 00426. Replay cursor tests directly from saved square pixels on CPU."""
import hashlib
import json

import numpy as np

import cursor_check as base
from cursor_check import array, require


SWITCH = tuple(100000+i for i in (0, 1, 2, 4, 8, 16, 32, 500))
LONG = tuple(sorted({*base.SAVES, *SWITCH, 302000, 306000, 312000}))
SCHEDULE = {name: LONG for name in ("Ordinary", "Slow", "Random", "Thirty")}
SCHEDULE["Fresh"] = SWITCH
CODES = np.frombuffer(b"UDLRC", dtype="S1")


def render():
    images = base.render()
    for x in range(8, 49, 10):
        images[:, :, 4:12, x:x+8] = 48
    return images


def lights():
    """Independent permutations in trial, decision, frame order, even for unused slots."""
    rng = np.random.default_rng(42602)
    spots = np.full((396*24*4, 64), 48, np.uint8)
    for row in spots:
        row[rng.permutation(64)[:48]] = 225
    return spots.reshape(396, 24, 4, 8, 8)


def decode(squares):
    """An integer comparison across the entire four-frame interval for each command."""
    array(squares, (*squares.shape[:-4], 4, 5, 8, 8), np.uint8, "command squares")
    totals = np.stack([squares[..., :, i, :, :].sum(axis=(-3, -2, -1), dtype=np.int32)
                       for i in range(5)], axis=-1)
    order = np.argsort(totals, axis=-1)[..., -2:]
    top = np.take_along_axis(totals, order, axis=-1)
    return np.where(top[..., 1] > top[..., 0], CODES[order[..., 1]], b"?")


def simulate(starts, squares, images, light):
    """Derive actions and terminal states without using saved positions or training code."""
    n = len(starts)
    array(squares, (n, 24, 4, 5, 8, 8), np.uint8, "square forecasts")
    array(light, (n, 24, 4, 8, 8), np.uint8, "feedback lights")
    c, target, second = starts.T
    single = c == target
    history = np.repeat(images[c, target, None], 24, axis=1)
    actions = np.zeros((n, 24), "S1")
    boards = np.full((n, 25, 2), -1, np.int16)
    boards[:, 0] = starts[:, :2]
    hit = np.zeros((n, 2), np.int16)
    digest = hashlib.sha256()
    commands = decode(squares)
    active = np.arange(n)
    for t in range(24):
        if not len(active):
            break
        digest.update(np.ascontiguousarray(history[active]))
        action = actions[active, t] = commands[active, t]
        old, goal = boards[active, t].T
        new = base.move(old, action)
        hit_now = (action == b"C") & (old == goal)
        first = hit_now & (hit[active, 0] == 0)
        hit[active[first], 0] = t+1
        hit[active[hit_now & ~first], 1] = t+1
        next_goal = np.where(first & ~single[active], second[active], goal)
        boards[active, t+1, 0] = new
        boards[active, t+1, 1] = next_goal

        # The simulator acknowledges the readout on the old board. A tie lights nothing.
        signal = np.repeat(images[old, goal, None], 4, axis=1)
        for letter, x in zip(CODES, range(8, 49, 10), strict=True):
            rows = action == letter
            signal[rows, :, 4:12, x:x+8] = light[active[rows], t]
        history[active, :16] = history[active, 8:]
        history[active, 16:20] = signal
        history[active, 20:] = images[new, next_goal, None]
        active = np.flatnonzero(~single & (hit[:, 1] == 0) & (t+1 < hit[:, 0]+12))
    require(not len(active), "Unfinished trial")
    return dict(actions=actions, boards=boards, hit=hit, history_sha256=np.array(digest.hexdigest()))


def recount(data, starts, images, light):
    keys = {"starts", "squares", "actions", "boards", "hit", "examples", "forecasts", "history_sha256"}
    require(set(data) == keys, "Unexpected square test fields")
    array(data["starts"], (396, 3), np.int16, "starts")
    require(np.array_equal(data["starts"], starts), "Changed cursor test layouts")
    result = simulate(starts, data["squares"], images, light)
    for key, expected in result.items():
        actual = array(data[key], expected.shape, expected.dtype, key)
        require(np.array_equal(expected, actual), f"Different reconstructed {key}")
    actions, boards, hit = (result[k] for k in ("actions", "boards", "hit"))
    unused = actions == b""
    require(not data["squares"][unused].any(), "Nonzero square padding")
    ids = array(data["examples"], (4,), np.int16, "examples")
    require(ids.tolist() == [0, 1, 180, 181], "Wrong saved examples")
    sample = array(data["forecasts"], (4, 24, 8, 64, 64), np.uint8, "forecasts")
    patches = np.stack([sample[:, :, :4, 4:12, x:x+8] for x in range(8, 49, 10)], axis=3)
    require(np.array_equal(patches, data["squares"][ids]) and not sample[unused[ids]].any(),
            "Square pixels and saved full frames disagree")
    groups = {}
    for name, rows in (("held", slice(180)), ("seen", slice(180, 360))):
        groups[name] = base.score(starts[rows], actions[rows], boards[rows], hit[rows])
    groups["click"] = dict(n=36, hit=int((hit[360:, 0] == 1).sum()),
                           unreadable=int((actions[360:, 0] == b"?").sum()))
    return groups


def identical(folder, ordinary, tick):
    """A common start or fork must reproduce the same actions and raw forecasts."""
    for name in (f"state_{tick}.json", f"test_{tick}.json"):
        require(json.loads((folder/name).read_text()) == json.loads((ordinary/name).read_text()),
                f"Unmatched start at {folder.name} {name}")
    name = f"forecasts/{tick}.npz"
    with (np.load(folder/name, allow_pickle=False) as raw,
          np.load(ordinary/name, allow_pickle=False) as source):
        require(set(raw) == set(source), "Different forecast keys")
        for k in raw:
            np.testing.assert_array_equal(raw[k], source[k], strict=True)


def verify(out):
    starts, legal = base.trials()
    base.check_layouts(starts)
    with np.load(out/"demos.npz", allow_pickle=False) as demos:
        for key, size, seed in (("teach", 100000, 42202), ("return", 12000, 42203)):
            data = array(demos[key], (size, 4), np.uint8, key)
            counts = base.demonstration(data, seed, starts, legal)
            print(key, "verified all decisions and spawns, familiar pairs", np.count_nonzero(counts))
    images, light = render(), lights()
    for arm, ticks in SCHEDULE.items():
        folder = out/arm
        require({p.name for p in (folder/"forecasts").glob("*.npz")} ==
                {f"{t}.npz" for t in ticks} and
                {p.name for p in folder.glob("test_*.json")} == {f"test_{t}.json" for t in ticks},
                f"Wrong frozen test schedule for {arm}")
        for tick in ticks:
            state = json.loads((folder/f"state_{tick}.json").read_text())
            vector = np.load(folder/"weights"/f"{tick}.npy", mmap_mode="r", allow_pickle=False)
            array(vector, (2699200,), np.float32, "predictor")
            digest = hashlib.sha256(vector).hexdigest()
            require(state["tick"] == state["steps"] == tick and state["sha256"] == digest and
                    np.isfinite(vector).all(), f"Invalid weights at {arm} {tick}")
            with np.load(folder/"forecasts"/f"{tick}.npz", allow_pickle=False) as f:
                row = dict(tick=tick, sha256=digest, **recount(dict(f), starts, images, light))
            require(row == json.loads((folder/f"test_{tick}.json").read_text()),
                    f"Different scores at {arm} {tick}")
            print(arm, tick, "replayed 396 histories, first and both",
                  row["held"]["hit"], row["held"]["second"], flush=True)
        if arm != "Ordinary":
            identical(folder, out/"Ordinary", ticks[0])

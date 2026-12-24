"""Task 00422. Replay scored commands using saved pixels and independent board dynamics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from world.printed_glyphs import ALPHABET, glyphs

SAVES = (0, 32, 100, 500, 2000, 6000, 12000, 24000, 48000, 75000, 100000,
         100032, 100500, 110000, 200000, 300000, 300032, 300100, 300500)
COMMANDS = b"UDLRC"
PAPER = 22
LETTERS = glyphs(16)
TEMPLATES = np.vstack((LETTERS.reshape(len(ALPHABET), -1),
                       np.full((1, 256), PAPER, np.uint8))).astype(np.float64)
SIGNALS = np.full((256, 16, 16), PAPER, np.uint8)
for command in COMMANDS:
    SIGNALS[command] = LETTERS[ALPHABET.index(chr(command))]


def require(value, message):
    if not value:
        raise ValueError(message)


def array(x, shape, dtype, name):
    require(x.shape == shape and x.dtype == np.dtype(dtype), f"Wrong {name} layout")
    return x


def decode(tiles):
    """Full-template squared distances, including other letters, punctuation and blank."""
    array(tiles, (*tiles.shape[:-3], 4, 16, 16), np.uint8, "command tiles")
    x = tiles.reshape(-1, 256).astype(np.float64)
    d = (x*x).sum(1)[:, None]+(TEMPLATES*TEMPLATES).sum(1)-2*(x@TEMPLATES.T)
    best = d.min(1)
    # RMS <= (225-22)/5. Keep both sides of the comparison integral.
    clear = (25*best <= 256*203**2) & ((d == best[:, None]).sum(1) == 1)
    codes = np.frombuffer((ALPHABET+"?").encode("ascii"), dtype=np.uint8)
    votes = np.where(clear, codes[d.argmin(1)], ord("?")).reshape(-1, 4)
    out = np.full(len(votes), ord("?"), np.uint8)
    for ch in COMMANDS:
        out[(votes == ch).sum(1) >= 3] = ch
    return out.view("S1").reshape(tiles.shape[:-3])


def render():
    """Each ordered pair of row-major cells has one exact unmarked observation."""
    images = np.full((36, 36, 64, 64), PAPER, np.uint8)
    for cell in range(36):
        x, y = 12+8*(cell % 6), 20+8*(cell//6)
        images[:, :, y-3:y+4, x-3:x+4] = 37
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                if 6 <= dx*dx+dy*dy <= 12:
                    images[:, cell, y+dy, x+dx] = 246
        images[cell, :, y-2:y+3, x] = 168
        images[cell, :, y, x-2:x+3] = 168
    return images


def teacher(cursor, target):
    a = np.sign(target % 6-cursor % 6)
    b = np.sign(target//6-cursor//6)
    return np.select([a > 0, a < 0, b > 0, b < 0], [b"R", b"L", b"D", b"U"], default=b"C")


def distance(cursor, target):
    return np.abs(cursor % 6-target % 6)+np.abs(cursor//6-target//6)


def move(cursor, ch):
    x = cursor % 6+(ch == b"R")-(ch == b"L")
    y = cursor//6+(ch == b"D")-(ch == b"U")
    return x.clip(0, 5)+6*y.clip(0, 5)


def simulate(starts, tiles, images):
    """Recreate all observations. The only forecast input here is the four command tiles."""
    n = len(starts)
    array(starts, (n, 3), np.int16, "starts")
    array(tiles, (n, 24, 4, 16, 16), np.uint8, "glyphs")
    c, t, next_t = starts.T
    clicks = c == t
    require(((starts[:, :2] >= 0) & (starts[:, :2] < 36)).all()
            and (next_t[clicks] == -1).all() and (next_t[~clicks] >= 0).all()
            and (next_t < 36).all() and (next_t != t).all(), "Invalid target sequence")
    history = np.repeat(images[c, t, None], 24, axis=1)
    actions = np.zeros((n, 24), "S1")
    boards = np.full((n, 25, 2), -1, np.int16)
    boards[:, 0] = starts[:, :2]
    hit = np.zeros((n, 2), np.int16)
    digest = hashlib.sha256()
    votes = decode(tiles)
    active = np.arange(n)
    for j in range(24):
        if not len(active):
            break
        digest.update(np.ascontiguousarray(history[active]))
        a = actions[active, j] = votes[active, j]
        old, target = boards[active, j].T
        new = move(old, a)
        success = (a == b"C") & (old == target)
        first = success & (hit[active, 0] == 0)
        hit[active[first], 0] = j+1
        hit[active[success & ~first], 1] = j+1
        spawn = first & ~clicks[active]
        goal = np.where(spawn, next_t[active], target)
        boards[active, j+1, 0] = new
        boards[active, j+1, 1] = goal

        # The signal contains the acknowledged command on the old board. The
        # next observation reflects the true move, including blocked and null steps.
        signal = images[old, target]
        signal[:, :16, :16] = SIGNALS[a.view(np.uint8)]
        history[active, :16] = history[active, 8:]
        history[active, 16:20] = signal[:, None]
        history[active, 20:] = images[new, goal, None]
        # A successful click grants 12 further actions from that step, with history.
        active = np.flatnonzero(~clicks & (hit[:, 1] == 0) & (j+1 < hit[:, 0]+12))
    return dict(actions=actions, boards=boards, hit=hit, history_sha256=np.array(digest.hexdigest()))


def score(starts, actions, boards, hit):
    """Read success times from the reconstructed path. Any shortest route is valid."""
    c, t, next_t = starts.T
    first, second = hit.T
    issued = actions[:, 0]
    d1, d2 = distance(c, t), distance(t, next_t)
    a = (first-1-d1)[first > 0]
    b = (second-first-1-d2)[second > 0]
    require((a >= 0).all() and (b >= 0).all(), "Click before minimum path length")
    return dict(n=len(c), readable=int((issued != b"?").sum()),
                teacher=int((issued == teacher(c, t)).sum()),
                closer=int((distance(boards[:, 1, 0], t) < d1).sum()),
                reached=int((boards[:, :, 0] == t[:, None]).any(1).sum()),
                hit=len(a), shortest=int((a == 0).sum()), excess=int(a.sum()),
                second=len(b), second_shortest=int((b == 0).sum()), second_excess=int(b.sum()),
                moves=int((actions != b"").sum()), unreadable=int((actions == b"?").sum()))


def recount(data, starts, images):
    keys = {"starts", "glyphs", "actions", "boards", "hit", "examples", "forecasts", "history_sha256"}
    require(set(data) == keys, "Unexpected forecast fields")
    array(data["starts"], (396, 3), np.int16, "starts")
    require(np.array_equal(data["starts"], starts), "Changed evaluation starts")
    result = simulate(starts, data["glyphs"], images)
    for key, expected in result.items():
        actual = array(data[key], expected.shape, expected.dtype, key)
        require(np.array_equal(expected, actual), f"Different reconstructed {key}")
    actions, boards, hit = (result[key] for key in ("actions", "boards", "hit"))
    idle = actions == b""
    require(not data["glyphs"][idle].any(), "Nonzero glyph padding")
    ids = array(data["examples"], (4,), np.int16, "examples")
    require(ids.tolist() == [0, 1, 180, 181], "Different saved examples")
    examples = array(data["forecasts"], (4, 24, 8, 64, 64), np.uint8, "forecasts")
    require(np.array_equal(examples[:, :, :4, :16, :16], data["glyphs"][ids])
            and not examples[idle[ids]].any(), "Forecast and command pixels disagree")
    groups = {}
    for name, rows in (("held", slice(180)), ("seen", slice(180, 360))):
        groups[name] = score(starts[rows], actions[rows], boards[rows], hit[rows])
    groups["click"] = dict(n=36, hit=int((hit[360:, 0] == 1).sum()),
                           unreadable=int((actions[360:, 0] == b"?").sum()))
    return groups


def directions(pairs):
    a, b = pairs[:, :2].T
    return 3*np.sign(b % 6-a % 6)+np.sign(b//6-a//6)


def eligible(held):
    """Trace held-out states backwards under the deterministic demonstration policy."""
    cursor, target = np.indices((36, 36))
    successor = move(cursor, teacher(cursor, target))
    blocked = np.zeros((36, 36), bool)
    blocked[held[:, 0], held[:, 1]] = True
    for _ in range(10):  # At most ten moves to reach a target.
        blocked |= blocked[successor, target]
    return np.argwhere((cursor != target) & ~blocked)


def trials():
    """Regenerate the matched samples with a direction code and an eligibility matrix."""
    rng = np.random.default_rng(42201)
    pairs = np.argwhere(~np.eye(36, dtype=bool))
    directions_all = directions(pairs)
    for _ in range(10000):
        chunks = []
        for d in dict.fromkeys(directions_all):
            pool = pairs[directions_all == d]
            k = 15 if abs(d) in (1, 3) else 30
            chunks.append(pool[rng.choice(len(pool), k, replace=False)])
        held = np.vstack(chunks)
        legal = eligible(held)
        if min(len(np.unique(p[:, 0])) for p in (held, legal)) != 36:
            continue
        rng.shuffle(held)
        available = np.ones(len(legal), bool)
        seen = []
        for d, length in zip(directions(held), distance(*held.T), strict=True):
            choices = np.flatnonzero(available & (directions(legal) == d)
                                     & (distance(*legal.T) == length))
            if not len(choices):
                break
            i = rng.choice(choices)
            available[i] = False
            seen.append(legal[i])
        if len(seen) != len(held):
            continue
        groups = []
        for p in (held, np.array(seen)):
            following = [rng.choice(p[p[:, 0] == goal, 1]) for goal in p[:, 1]]
            groups.append(np.column_stack((p, following)))
        cells = np.arange(36)
        click = np.column_stack((cells, cells, -np.ones(36, int)))
        return np.vstack((*groups, click)).astype(np.int16), legal
    raise ValueError("Could not reproduce the cursor test splits")


def check_layouts(starts):
    held, seen = starts[:180], starts[180:360]
    require(len(np.unique(starts[:360, :2], axis=0)) == 360, "Repeated or overlapping starts")
    require(np.array_equal(directions(held), directions(seen))
            and np.array_equal(distance(*held[:, :2].T), distance(*seen[:, :2].T)),
            "Starts are not individually matched on direction and distance")
    axes = np.abs(directions(held))
    require((axes == 3).sum() == (axes == 1).sum() == 30 and (axes != 0).all(),
            "Wrong row or column quotas")
    for group in (held, seen):
        pairs = set(map(tuple, group[:, :2]))
        require(all(tuple(row) in pairs for row in group[:, 1:]), "Second target outside split")


def demonstration(rows, seed, starts, legal):
    """Check every start, intermediate state, click spawn and two-target reset."""
    c, t, after, reset = rows.T.astype(np.int16)
    require(rows.dtype == np.uint8 and max(c.max(), t.max(), after.max()) < 36
            and reset.max() <= 1, "Invalid demonstration fields")
    clicked = c == t
    fresh = np.r_[True, (clicked & (np.cumsum(clicked) % 2 == 0))[:-1]]
    require(np.array_equal(fresh, reset), "Unexpected history reset")
    require(np.array_equal(t != after, clicked), "Wrong target change")
    following = move(c, teacher(c, t))
    counts = np.bincount(36*c+t, minlength=36*36).reshape(36, 36)
    held, seen = starts[:180, :2].T, starts[180:360, :2].T
    forbidden = np.zeros_like(counts, bool)
    forbidden[tuple(held)] = True
    require(not counts[tuple(held)].any() and not forbidden[following, after].any(),
            "Held-out pair present in demonstration or spawn")
    carry = ~fresh[1:]
    require(np.array_equal(following[:-1][carry], c[1:][carry])
            and np.array_equal(after[:-1][carry], t[1:][carry]), "Teacher path discontinuity")
    rng = np.random.default_rng(seed)
    choices = [legal[legal[:, 0] == i, 1] for i in range(36)]
    for i in np.flatnonzero(fresh | clicked):
        if fresh[i]:
            a, b = legal[rng.integers(len(legal))]
            require(a == c[i] and b == t[i], f"Wrong seeded start at decision {i+1}")
        if clicked[i]:
            require(rng.choice(choices[c[i]]) == after[i], f"Wrong seeded spawn at decision {i+1}")
    return counts[tuple(seen)]


def run(out):
    starts, legal = trials()
    check_layouts(starts)
    with np.load(out/"demos.npz", allow_pickle=False) as demos:
        for key, length, seed in (("teach", 100000, 42202), ("return", 500, 42203)):
            data = array(demos[key], (length, 4), np.uint8, key)
            counts = demonstration(data, seed, starts, legal)
            print(key, length, "decisions, no held-out pairs or spawns. Familiar pairs exposed",
                  np.count_nonzero(counts), "of 180, min/total/max", counts.min(), counts.sum(),
                  counts.max(), flush=True)
    images = render()
    folder = out/"forecasts"
    require({p.name for p in folder.glob("*.npz")} == {f"{t}.npz" for t in SAVES}
            and {p.name for p in out.glob("test_*.json")} == {f"test_{t}.json" for t in SAVES},
            "Unexpected forecast or test schedule")
    for tick in SAVES:
        state = json.loads((out/f"state_{tick}.json").read_text())
        weights = np.load(out/"weights"/f"{tick}.npy", mmap_mode="r", allow_pickle=False)
        array(weights, (2699200,), np.float32, "predictor")
        digest = hashlib.sha256(weights).hexdigest()
        require(state["tick"] == state["steps"] == tick and state["sha256"] == digest
                and np.isfinite(weights).all(), f"Invalid predictor at {tick}")
        with np.load(folder/f"{tick}.npz", allow_pickle=False) as f:
            row = dict(tick=tick, sha256=digest, **recount(dict(f), starts, images))
        require(row == json.loads((out/f"test_{tick}.json").read_text()),
                f"Different cursor scores at {tick}")
        print(tick, "matched 396 histories and trajectories. First / both clicks held",
              row["held"]["hit"], row["held"]["second"], "seen", row["seen"]["hit"],
              row["seen"]["second"], "single C", row["click"]["hit"], flush=True)
    print("Verified", len(SAVES), "sets of deployed actions and all scores from command pixels.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)

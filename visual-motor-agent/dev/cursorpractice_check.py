"""Task 00438. Independently replay unassisted games and match the two off-route controls."""
from functools import lru_cache
import hashlib
import json

import numpy as np

import cursor_check as base
from cursor_check import array, require
import cursorblock_check as block
from deepgrowth_scores import identical
from ratecontrol_check import verified
from selfplay_scores import all_moves
import square_check

BLOCKS = "2ddcd222d9a70a8b06d9823a500d4a1ed27454553a6b9c475bf78517a0ceff24"
CLEAR = (0, 75000, 100000)


def off_route(standard):
    """Build the control independently, then walk each empty-board teacher path."""
    cursor, goal = standard[:180, :2].T
    y, x = divmod(goal, 6)
    obstacle = np.where(cursor//6 == y, 6*(y ^ 1)+x, 6*y+(x ^ 1))
    starts = np.column_stack((cursor, goal, obstacle))
    position = cursor.copy()
    for _ in range(10):
        require((position != obstacle).all(), "Control obstructs a demonstration")
        position = base.move(position, base.teacher(position, goal))
    require((position == goal).all() and (goal != obstacle).all(), "Invalid control goal")
    return starts


def recount_clear(data, standard, images, light, sha):
    """Only the first goal is matched. A hit or the twelfth decision ends a control."""
    starts = off_route(standard["starts"])
    np.testing.assert_array_equal(data["starts"], starts, strict=True)
    np.testing.assert_array_equal(data["weights_sha256"], np.array(sha), strict=True)
    replay = block.simulate(starts, data["squares"], images, light[:180, :12])
    require(set(data) == set(replay) | {"starts", "squares", "origin", "weights_sha256"},
            "Wrong control fields")
    for k, expected in replay.items():
        np.testing.assert_array_equal(data[k], expected, strict=True, err_msg=k)
    actions, boards, hit = (replay[k] for k in ("actions", "boards", "hit"))
    origin = array(data["origin"], (180, 12, 4, 9), np.uint8, "origin forecasts")
    unused = actions == b""
    require(not origin[unused].any() and not data["squares"][unused].any(), "Nonzero control padding")
    c, g, b = starts.T
    shortest = 1+base.distance(c, g)
    require(((hit == 0) | (hit >= shortest)).all(), "Impossible control click")
    collision = ~unused & (base.move(boards[:, :-1, 0], actions) == b[:, None])
    bumped = collision.any(axis=1)
    done = hit > 0
    first = actions[:, 0]
    empty = standard["actions"][:180, 0]
    baseline = standard["hit"][:180, 0] > 0
    return dict(n=len(hit), hit=int(done.sum()), shortest=int((hit == shortest).sum()),
                moves=int((~unused).sum()), collisions=int(collision.sum()), collided=int(bumped.sum()),
                collision_free=int((done & ~bumped).sum()), recovered=int((done & bumped).sum()),
                reached=int((boards[:, :, 0] == g[:, None]).any(axis=1).sum()),
                teacher=int((first == base.teacher(c, g)).sum()), first_click=int((first == b"C").sum()),
                changed=int((first != empty).sum()), click_without=int((empty == b"C").sum()),
                empty_hit=int(baseline.sum()), gained=int((done & ~baseline).sum()),
                lost=int((baseline & ~done).sum()))


def _read(path):
    with np.load(path, allow_pickle=False) as raw:
        return dict(raw)


@lru_cache(maxsize=1)
def _fixtures():
    starts, _ = base.trials()
    base.check_layouts(starts)
    return starts, square_check.render(), square_check.lights(), block.lights()


def _weight_hash(path, state, t):
    w = array(np.load(path, allow_pickle=False), (2699200,), np.float32, "control predictor")
    sha = hashlib.sha256(w).hexdigest()
    require(np.isfinite(w).all() and json.loads(state.read_text()) == dict(tick=t, sha256=sha),
            "Wrong control checkpoint")
    return sha


def recount(folder, t, parent, files, blocks, prior):
    """Read unassisted vm-00423 tests, then verify matched controls from both studies."""
    def new(name):
        data = _read(folder/"forecasts"/name)
        if t == 0 and folder.name == "Explorer":
            identical(_read(folder.parent/"Ordinary"/"forecasts"/name), data)
        return data

    def old(name):
        return verified(blocks, prior, f"arms/{folder.name}/{name}")

    starts, images, lighting, block_light = _fixtures()
    empty = new(f"{t}.npz")
    row = square_check.recount(empty, starts, images, lighting)
    row["held"]["correct_moves"] = all_moves(empty["boards"], empty["actions"], row["held"])
    row.update(block.recount_blocks(new(f"block_{t}.npz"), images, block_light))
    if t in CLEAR:
        current = _weight_hash(folder/"weights"/f"{t}.npy", folder/f"state_{t}.json", t)
        earlier = _weight_hash(old(f"weights/{t}.npy"), old(f"state_{t}.json"), t)
        reference = _read(old(f"forecasts/{t}.npz"))
        square_check.recount(reference, starts, images, lighting)
        if t == 0:
            identical(_read(verified(parent, files, "Ordinary/forecasts/100000.npz")), reference)
        row["clear"] = recount_clear(new(f"clear_{t}.npz"), empty, images, lighting, current)
        row["prior_clear"] = recount_clear(new(f"prior_clear_{t}.npz"), reference, images, lighting, earlier)
    return row

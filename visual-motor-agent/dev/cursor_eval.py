"""Task 00422. Frozen cursor play from predicted command pixels alone."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import cursor_world as world
from folio_eval import archive
from folio_train import initial
from priming_audit import require
from stream_live import save


PAIRS, LIMIT, BATCH = 180, 12, 64
EXAMPLES = (0, 1, PAIRS, PAIRS + 1)


def trials():
    """The two matched groups come first. A negative next target denotes a click check."""
    parts = world.splits()
    held, seen = (parts[k] for k in ("held", "seen"))
    require(held.shape == seen.shape == (PAIRS, 3), "Wrong cursor test sizes")
    cells = np.arange(36)
    click = np.column_stack((cells, cells, np.full(36, -1)))
    return np.vstack((held, seen, click)).astype(np.int16)


def rollout(starts, predict, examples=EXAMPLES):
    """Keep a separate simulator and history per start. Each call sees only active histories.

    Each hit time is absolute, one-based, with zero for a failure. The terminal board
    follows the last action. There is no third target after a successful second click.
    """
    n, steps = len(starts), 2*LIMIT
    examples = np.asarray(examples, dtype=np.int16)
    require(starts.shape == (n, 3) and starts.dtype == np.int16 and
            ((starts[:, :2] >= 0) & (starts[:, :2] < 36)).all() and
            ((starts[:, 2] >= -1) & (starts[:, 2] < 36)).all() and
            (starts[:, 1] != starts[:, 2]).all() and
            np.array_equal(starts[:, 0] == starts[:, 1], starts[:, 2] == -1),
            "Invalid cursor starts")
    require(examples.ndim == 1 and ((0 <= examples) & (examples < n)).all() and
            len(np.unique(examples)) == len(examples), "Invalid example indices")
    history = np.empty((n, 24, 64, 64), np.uint8)
    boards = np.full((n, steps+1, 2), -1, np.int16)
    boards[:, 0] = starts[:, :2]
    for i, (cursor, target) in enumerate(boards[:, 0]):
        history[i] = world.draw(int(cursor), int(target))

    actions = np.full((n, steps), b"", "S1")
    glyphs = np.zeros((n, steps, 4, 16, 16), np.uint8)
    forecasts = np.zeros((len(examples), steps, 8, 64, 64), np.uint8)
    hit = np.zeros((n, 2), np.int16)
    live = np.ones(n, bool)
    digest = hashlib.sha256()
    for step in range(steps):
        rows = np.flatnonzero(live)
        if not len(rows):
            break
        inputs = np.ascontiguousarray(history[rows])
        digest.update(inputs)
        frames = predict(inputs)
        require(frames.shape == (len(rows), 8, 64, 64) and frames.dtype == np.uint8,
                "Invalid cursor forecast")
        glyphs[rows, step] = frames[:, :4, :16, :16]
        selected = live[examples]
        forecasts[selected, step] = frames[np.searchsorted(rows, examples[selected])]
        commands = world.decode(frames)
        actions[rows, step] = commands
        for i, row in enumerate(rows):
            action = str(commands[i])
            cursor, target = map(int, boards[row, step])
            require(action in (*world.COMMANDS, "?"), "Unexpected cursor command")
            after = world.move(cursor, action)
            goal = target
            single = starts[row, 2] == -1
            if action == "C" and cursor == target:
                leg = int(hit[row, 0] != 0)
                hit[row, leg] = step+1
                if leg == 0 and not single:
                    goal = int(starts[row, 2])
            boards[row, step+1] = after, goal
            # Initially the allowance ends at 12. A hit on step t extends it to t+12.
            live[row] = not single and not hit[row, 1] and step+1 < LIMIT+hit[row, 0]
            if live[row]:
                history[row, :16] = inputs[i, 8:]
                history[row, 16:20] = world.draw(cursor, target, action)
                history[row, 20:] = world.draw(after, goal)
    require(not live.any(), "Unfinished cursor starts")
    return dict(starts=starts, boards=boards, actions=actions, hit=hit, glyphs=glyphs,
                examples=examples, forecasts=forecasts, history_sha256=np.array(digest.hexdigest()))


def group(starts, boards, actions, hit):
    """Count each outcome once per start. Excess is a sum over successful paths only."""
    first = actions[:, 0]
    expected = np.array([world.teacher(int(x), int(y)) for x, y, _ in starts], dtype="S1")

    def distance(a, b):
        return np.abs(a//6 - b//6) + np.abs(a%6 - b%6)

    x, y, z = starts.T
    cost = distance(x, y)
    # Include reaching the ring with the last allowed move, even without a click.
    reached = (boards[:, :LIMIT+1, 0] == y[:, None]).any(axis=1)
    done, both = hit[:, 0] > 0, hit[:, 1] > 0
    extra = (hit[:, 0]-cost-1)[done]
    extra2 = (hit[:, 1]-hit[:, 0]-distance(y, z)-1)[both]
    require((reached | ~done).all() and (done | ~both).all() and
            (extra >= 0).all() and (extra2 >= 0).all(), "Impossible cursor success")
    return dict(n=len(first), readable=int((first != b"?").sum()),
                teacher=int((first == expected).sum()),
                closer=int((distance(boards[:, 1, 0], y) < cost).sum()),
                reached=int(reached.sum()), hit=len(extra), shortest=int((extra == 0).sum()),
                excess=int(extra.sum()), second=len(extra2), second_shortest=int((extra2 == 0).sum()),
                second_excess=int(extra2.sum()), moves=int((actions != b"").sum()),
                unreadable=int((actions == b"?").sum()))


def scores(data):
    def part(i):
        sl = slice(i*PAIRS, (i+1)*PAIRS)
        return group(*(data[k][sl] for k in ("starts", "boards", "actions", "hit")))

    click = data["actions"][2*PAIRS:, 0]
    require(len(click) == 36, "Missing single-step click tests")
    return dict(held=part(0), seen=part(1),
                click=dict(n=len(click), hit=int((click == b"C").sum()),
                           unreadable=int((click == b"?").sum())))


def vector(out, tick, follow=False):
    path = out/f"state_{tick}.json"
    if follow:
        # The trainer publishes this marker atomically after the weight array.
        deadline = time.monotonic() + 1200
        while not path.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Still waiting for {path}")
            time.sleep(1)
    state = json.loads(path.read_text())
    weights = np.load(out/"weights"/f"{tick}.npy", allow_pickle=False)
    require(weights.shape == (2699200,) and weights.dtype == np.float32 and
            np.isfinite(weights).all() and hashlib.sha256(weights).hexdigest() == state["sha256"]
            and state["steps"] == state["tick"] == tick, "Invalid cursor checkpoint")
    return weights


@torch.inference_mode()
def predict(codec, net, history, device):
    """One eight-frame forecast. Both predicted codes are offsets from the last real code."""
    batches = []
    for frames in torch.from_numpy(history).split(BATCH):
        z = codec.codes(frames.to(device))
        batches.append(codec.paint(z[:, -1:] + net.ahead_block(z)))
    pixels = torch.cat(batches)
    require(torch.isfinite(pixels).all().item(), "Nonfinite cursor forecast")
    return (255*pixels).round().clamp(0, 255).byte().cpu().numpy()


@torch.inference_mode()
def evaluate(out, vision, follow=False):
    from cursor_train import SAVES

    torch.use_deterministic_algorithms(True)
    codec, net = initial(vision, "cuda")
    require(not codec.training and not net.training and
            not any(p.requires_grad for model in (codec, net) for p in model.parameters()),
            "Cursor policy must be frozen")
    starts = trials()
    directory = out/"forecasts"
    directory.mkdir(exist_ok=True)
    for tick in SAVES:
        weights = vector(out, tick, follow)
        torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
        data = rollout(starts, lambda history: predict(codec, net, history, "cuda"))
        save(directory/f"{tick}.npz", data)
        row = dict(tick=tick, sha256=hashlib.sha256(weights).hexdigest(), **scores(data))
        archive(out/f"test_{tick}.json", row, False)
        print("Cursor", tick, "held", row["held"], "seen", row["seen"], "click", row["click"],
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    evaluate(**vars(parser.parse_args()))

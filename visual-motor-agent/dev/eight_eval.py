"""Task 00460. Frozen real-feedback games and the eight horizons of one forecast."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import cursor_eval as play
import cursor_world as cursor
import cursorblock_world as world
from cursorpractice_eval import off_route
import eight
from folio_eval import archive
from priming_audit import require
import square_world as squares
from stream_live import save
from visionloop_objects import classify


CLEAR = slice(0, 180)
DETOUR = slice(180, 324)
WARM = slice(324, 504)
GROUPS = {"clear": CLEAR, "detour": DETOUR, "warm": WARM}
# Forecast arrays keep the two sets of *identical* unblocked starts in that order.
PROBED = np.r_[0:180, 324:504]


def pick(rng, items):
    return items[rng.integers(len(items))]


def obstacle(rng, c, g, neighbor):
    avoid = {g, neighbor, *world.reserved(g), *(p for p, _ in cursor.path(c, g))}
    return pick(rng, [b for b in range(36) if b not in avoid])


def histories(clear, legal):
    """Chain paths backwards so the 24th prior move is a click into each held start."""
    rng = np.random.default_rng(46010)
    incoming = [[a for a, b in legal if b == c] for c in range(36)]
    states = np.empty((len(clear), 25, 3), np.int16)
    for i, (c, g, b) in enumerate(clear.astype(int)):
        path = [(c, g, b)]
        while len(path) < 25:
            c, g = pick(rng, incoming[c]), c
            b = obstacle(rng, c, g, b)
            path = [(p, g, b) for p, _ in cursor.path(c, g)] + [(g, g, b)] + path
        states[i] = path[-25:]
    actions = np.array([[cursor.COMMANDS.index(cursor.teacher(c, g)) for c, g, b in row[:-1]]
                        for row in states], np.int8)
    return states, actions


def futures(clear, legal):
    """A real eight-frame target, including randomly refreshed scenes for vision checks."""
    rng = np.random.default_rng(46011)
    outgoing = [[b for a, b in legal if a == c] for c in range(36)]
    states = np.empty((len(clear), 8, 3), np.int16)
    actions = np.empty((len(clear), 8), np.int8)
    for i, (c, g, b) in enumerate(clear.astype(int)):
        for t in range(8):
            key = cursor.teacher(c, g)
            actions[i, t] = cursor.COMMANDS.index(key)
            if key == "C":
                g = pick(rng, outgoing[c])
                b = obstacle(rng, c, g, b)
            else:
                require(cursor.move(c, key) != b, "Blocked demonstration")
                c = cursor.move(c, key)
            states[i, t] = c, g, b
    return states, actions


def render(states, actions, lights):
    return np.stack([eight.frame(s, int(a), x) for s, a, x in zip(
        states.reshape(-1, 3), actions.ravel(), lights.reshape(-1, 8, 8), strict=True
    )]).reshape(*actions.shape, 64, 64)


def probes():
    clear = off_route(play.trials())
    detour = world.trials()[72:216]
    require(clear.shape == (180, 3) and detour.shape == (144, 3), "Unexpected open probe sizes")
    _, legal = cursor.layouts()
    previous, prior_actions = histories(clear, legal)
    future, teacher = futures(clear, legal)
    # Matched lights for reset and warm starts. Use one speckle pattern per move.
    lights = squares.lights(324*12, 46012)[:, 0].reshape(324, 12, 8, 8)
    prior_lights = squares.lights(180*24, 46013)[:, 0].reshape(180, 24, 8, 8)
    target_lights = squares.lights(180*8, 46014)[:, 0].reshape(180, 8, 8, 8)
    return dict(starts=np.vstack([clear, detour, clear]), previous=previous, prior_actions=prior_actions,
                prior_lights=prior_lights, lights=np.vstack([lights, lights[:180]]), future=future,
                teacher=teacher, target_lights=target_lights, target=render(future, teacher, target_lights))


def initial_history(data):
    reset = np.stack([world.draw(*s) for s in data["starts"][:324]])
    prior = render(data["previous"][:, 1:], data["prior_actions"], data["prior_lights"])
    return np.concatenate([np.repeat(reset[:, None], 24, axis=1), prior])


def decode(pixels):
    """The vm444 sharp tile reader. Missing, duplicate and tied positions all fail."""
    labels = classify(pixels.reshape(-1, 4, 64, 64)).reshape(*pixels.shape[:2], 36)

    def locate(mask):
        n = mask.sum(-1)
        return np.where(n == 1, mask.argmax(-1), np.where(n, -2, -1))

    pos = np.stack([locate(np.isin(labels, (1, 3))), locate(np.isin(labels, (2, 3))),
                    locate(labels == 4)], axis=-1).astype(np.int16)
    pos[(labels == 5).any(-1)] = -3
    return pos


def rollout(starts, history, lights, predict, probed=PROBED):
    """Stop after the click. The terminal state records contact, before any random refresh."""
    n, limit = len(starts), lights.shape[1]
    boards = np.full((n, limit+1, 3), -1, np.int16)
    boards[:, 0] = starts
    totals = np.zeros((n, limit, 5), np.int32)
    actions = np.full((n, limit), -1, np.int8)
    hit = np.zeros(n, np.int16)
    inputs = hashlib.sha256()
    for t in range(limit):
        alive = np.flatnonzero(hit == 0)
        if not len(alive):
            break
        batch = np.ascontiguousarray(history[alive])
        inputs.update(batch)
        pixels = predict(batch)
        require(pixels.shape == (len(alive), 8, 64, 64) and pixels.dtype == np.uint8, "Invalid forecast")
        if t == 0:
            forecast = pixels[probed].copy()
        actions[alive, t] = eight.actions(pixels[:, 0])
        for j, x in enumerate(squares.X):
            totals[alive, t, j] = pixels[:, 0, 4:12, x:x+8].sum((-2, -1), dtype=np.int32)
        history[alive, :-1] = batch[:, 1:]
        for i in alive:
            c, g, b = map(int, boards[i, t])
            a = int(actions[i, t])
            key = cursor.COMMANDS[a]
            boards[i, t+1] = world.move(c, key, b), g, b
            if key == "C" and c == g:
                hit[i] = t+1
            else:
                history[i, -1] = eight.frame(boards[i, t+1], a, lights[i, t])
    np.testing.assert_array_equal(actions[:, 0], totals[:, 0].argmax(-1))
    predicted = eight.actions(forecast)
    np.testing.assert_array_equal(predicted[:, 0], actions[probed, 0])
    return dict(starts=starts, boards=boards, totals=totals, actions=actions, hit=hit,
                history_sha256=np.array(inputs.hexdigest()), forecast=forecast,
                predicted=predicted, decoded=decode(forecast))


@torch.inference_mode()
def evaluate(out, vision):
    torch.use_deterministic_algorithms(True)
    dest = out/"eval"
    dest.mkdir(exist_ok=True)
    codec, net = eight.initial(vision, "cuda")
    fixed = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    require(not any(m.training or any(p.requires_grad for p in m.parameters()) for m in (codec, net)),
            "Expected a frozen evaluator")
    data = probes()
    target = torch.from_numpy(data["target"])
    frames = torch.cat([codec.paint(codec.codes(x.cuda())) for x in target.split(64)])
    require(torch.isfinite(frames).all().item(), "Nonfinite reconstruction")
    data["ceiling"] = (255*frames).round().clamp(0, 255).byte().cpu().numpy()
    save(dest/"probes.npz", data)
    history = initial_history(data)

    def predict(images):
        return np.concatenate([eight.forecast(codec, net, x.cuda()).cpu().numpy()
                               for x in torch.from_numpy(images).split(64)])

    for phase, ticks in eight.SAVES.items():
        for tick in ticks:
            weights = np.load(out/phase/"weights"/f"{tick}.npy", allow_pickle=False)
            vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
            rows = rollout(data["starts"], history.copy(), data["lights"], predict)
            check_base(codec, fixed)
            np.testing.assert_array_equal(parameters_to_vector(net.parameters()).cpu().numpy(), weights, strict=True)
            rows["weights_sha256"] = np.array(hashlib.sha256(weights).hexdigest())
            if tick != ticks[-1]:
                del rows["forecast"]
            save(dest/f"{phase}_{tick}.npz", rows)
            print(phase, tick, "frozen clicks",
                  {k: int((rows["hit"][s] > 0).sum()) for k, s in GROUPS.items()}, flush=True)


def simulation(starts, actions):
    """Apply the predicted commands alone. Stop scoring a path when it clicks its target."""
    after = np.repeat(starts[:, None, :], actions.shape[1], axis=1)
    for i, (c, g, b) in enumerate(starts.astype(int)):
        for j, a in enumerate(actions[i]):
            if c == g and a == 4:
                after[i, j:] = -1
                break
            c = world.move(c, cursor.COMMANDS[a], b)
            after[i, j, 0] = c
    return after


def horizon(decoded, future, predicted=None, teacher=None):
    """Never count a random replacement as a required forecast. Do score the click command."""
    match = decoded == future
    own = teacher is None
    if own:
        valid = future[..., 0] >= 0
    else:
        clicked = np.cumsum(teacher == 4, axis=1)
        valid = clicked == 0
    exact = valid & match.all(-1)
    prefix = np.logical_and.accumulate(exact, axis=1)
    result = dict(boards=valid, cursor=valid & match[..., 0], goal=valid & match[..., 1],
                  block=valid & match[..., 2], exact=exact, prefix=prefix)
    if not own:
        commands = (clicked - (teacher == 4)) == 0
        correct = commands & (predicted == teacher)
        command_prefix = np.logical_and.accumulate(correct, axis=1)
        joint = correct & exact
        result.update(commands=commands, correct=correct, command_prefix=command_prefix,
                      joint=joint, joint_prefix=command_prefix & prefix)
    return {key: value.sum(0).tolist() for key, value in result.items()}


def score(data, rows):
    results = {}
    for name, s in GROUPS.items():
        boards, hit = rows["boards"][s], rows["hit"][s]
        locations = boards[..., 0]
        reached = (locations == boards[:, :1, 1]).any(1)
        revisited = (np.diff(np.sort(locations, axis=1), axis=1) == 0).any(1)
        row = results[name] = dict(games=len(boards), clicks=int((hit > 0).sum()),
                                   reached=int(reached.sum()), loop=int(((hit == 0) & revisited).sum()))
        if name == "detour":
            continue
        j = slice(0, 180) if name == "clear" else slice(180, 360)
        decoded = rows["decoded"][j]
        predicted = rows["predicted"][j]
        row["first"] = int((predicted[:, 0] == data["teacher"][:, 0]).sum())
        row["horizons"] = horizon(decoded, data["future"], predicted, data["teacher"])
        row["own"] = horizon(decoded, simulation(data["starts"][s], predicted))
    return results


def exposure(starts, before, after):
    """Count distinct layouts encountered by this checkpoint, with and without the blocker."""
    seen = np.vstack([before, after[-1:]])
    triples = set(map(tuple, seen))
    pairs = {(c, g) for c, g, b in triples}
    arrangements = {(g, b) for c, g, b in triples}

    def group(rows):
        layouts = set(map(tuple, rows))
        cg = {(c, g) for c, g, b in layouts}
        gb = {(g, b) for c, g, b in layouts}
        return dict(starts=len(layouts), seen_starts=len(layouts & triples),
                    cursor_target=len(cg), seen_cursor_target=len(cg & pairs),
                    target_block=len(gb), seen_target_block=len(gb & arrangements))

    results = {}
    for name in ("clear", "detour"):
        rows = starts[GROUPS[name]]
        vertical = rows[:, 1] % 6 == rows[:, 2] % 6
        results[name] = dict(all=group(rows), vertical=group(rows[vertical]), horizontal=group(rows[~vertical]))
    return results


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def summarize(out):
    dest = out/"eval"
    data = load(dest/"probes.npz")
    np.testing.assert_array_equal(decode(data["target"]), data["future"])
    np.testing.assert_array_equal(eight.actions(data["target"]), data["teacher"])
    starts, goal, teacher, ceiling = data["starts"], data["future"], data["teacher"], data["ceiling"]
    current = np.repeat(starts[CLEAR, None], 8, axis=1)
    control = horizon(current, goal, teacher, teacher)
    summary = dict(ceiling=horizon(decode(ceiling), goal, eight.actions(ceiling), teacher),
                   copy={k: control[k] for k in ("boards", "exact", "cursor", "goal", "block", "prefix")},
                   exposure={})
    with np.load(out/"play"/"stream.npz", allow_pickle=False) as stream:
        before, after = stream["before"], stream["after"]
    for phase, ticks in eight.SAVES.items():
        summary[phase] = {}
        for tick in ticks:
            rows = load(dest/f"{phase}_{tick}.npz")
            np.testing.assert_array_equal(rows["starts"], starts, strict=True)
            if tick == ticks[-1]:
                np.testing.assert_array_equal(decode(rows["forecast"]), rows["decoded"], strict=True)
                np.testing.assert_array_equal(eight.actions(rows["forecast"]), rows["predicted"], strict=True)
            result = summary[phase][str(tick)] = score(data, rows)
            if phase == "play":
                summary["exposure"][str(tick)] = exposure(starts, before[:tick], after[:tick])
            print(phase, tick, "correct teacher boards (reset, warm)",
                  result["clear"]["horizons"]["exact"], result["warm"]["horizons"]["exact"], flush=True)
    archive(dest/"summary.json", summary, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path)
    parser.add_argument("--scores", action="store_true")
    args = parser.parse_args()
    if not args.scores:
        require(args.vision is not None, "Pass --vision for vm444 Moving")
        evaluate(args.out, args.vision)
    summarize(args.out)

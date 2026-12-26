"""Tasks 474–477. Decide from imagined pixels, then ask the simulator once."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import eight
from folio_eval import archive
import mazecursor as maze
from mazecursor_eval import trace
import mazecursor_verify as game
from paired import probes
from paired_eval import append, boards, light
from pairedbase import initial
from priming_audit import require
from square_world import X
from stream_live import save


ARMS = {459: ('greedy', 'veto'), 460: ('veto', 'five'),
        461: ('five', 'four', 'eight'), 462: ('four', 'value')}
DEPTH = dict(greedy=1, veto=1, five=1, four=4, eight=8, value=4)
WEIGHTS = 'ef4fb67a05dc6a547239582a1b50ab5dc653a9d19728fc829c1a4b114ae8aae0'
BASELINE = 'e7433cd8d3581ca313a76acaccd78d904d4011b8a4788a50e185d1b9d5f69708'


def pinned(path, expected):
    with path.open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == expected, f'Wrong vm453 input {path}')
    return path


def brightness(policy):
    return np.stack([policy[..., 4:12, x:x+8].sum((-2, -1), dtype=np.int32) for x in X], -1)


def signals(start, branches, cursors, goals):
    """Read a click from the pre-command image, never from the random board that follows it."""
    origin = np.broadcast_to(start[:, None, :1], branches.shape[:2]+(1,))
    target = np.broadcast_to(start[:, None, 1:2], origin.shape)
    old = np.concatenate((origin, cursors[:, :, :-1]), 2)
    goal = np.concatenate((target, goals[:, :, :-1]), 2)
    click = branches == 4
    won = click & (old >= 0) & (old == goal)
    active = (branches >= 0) & ((np.cumsum(won, axis=-1)-won) == 0)
    unknown = ~click & ((old < 0) | (cursors < 0))
    stall = (click & ~won) | (~click & ~unknown & (old == cursors))
    return (active & won), (active & stall), (active & unknown)


def choose(policy, start, branches, cursors, goals, values=None):
    """Minimize time to a forecast click, stalls and ambiguity, then prefer policy order."""
    lamps = brightness(policy)
    if values is not None:
        require(values.shape == lamps.shape and np.isfinite(values).all(), 'Invalid learned values')
        order = np.lexsort((-lamps, -values))
    else:
        won, stalls, unknown = signals(start, branches, cursors, goals)
        first = np.where(won.any(-1), won.argmax(-1), won.shape[-1])
        order = np.lexsort((-lamps, unknown.sum(-1), stalls.sum(-1), first))
    return order[:, 0].astype(np.int8)


def forecast_branch(history, a, lamps, predict):
    issued = append(history, light(history[:, -1], a, lamps))
    return issued, predict(issued)


def dream(history, lamps, predict, depth):
    """Five commands, then greedy on the predicted pixels. No future lamp, board or simulator."""
    n = len(history)
    h = np.repeat(history, 5, axis=0)
    lamp = np.repeat(lamps, 5, axis=0)
    a = np.tile(np.arange(5, dtype=np.int8), n)
    path = np.empty((n, 5, depth), np.int8)
    cursors, goals = np.empty((2, *path.shape), np.int8)
    for i in range(depth):
        if i:
            a = eight.actions(predict(h))
        issued, images = forecast_branch(h, a, lamp, predict)
        if i == 0:
            first = images.reshape(n, 5, 64, 64)
        cells = boards(images).reshape(n, 5, 3)
        path[..., i] = a.reshape(n, 5)
        cursors[..., i] = cells[..., 0]
        goals[..., i] = cells[..., 1]
        if i+1 < depth:
            h = append(issued, light(images, a, lamp))
    return path, cursors, goals, first


def decide(arm, history, lamps, predict, critic=None):
    """The only inputs at decision time are images, the current light texture and frozen nets."""
    n = len(history)
    policy = predict(history)
    start = boards(history[:, -1])
    ids = np.arange(n)
    depth = DEPTH[arm]
    log = dict(policy=policy)
    if arm in ('greedy', 'veto'):
        order = np.argsort(-brightness(policy), kind='stable')
        a = order[:, 0].astype(np.int8)
        _, selected = forecast_branch(history, a, lamps, predict)
        cells = boards(selected)
        path = np.full((n, 5, 1), -1, np.int8)
        cursors, goals = np.full((2, n, 5, 1), -9, np.int8)
        path[ids, a, 0] = a
        cursors[ids, a, 0], goals[ids, a, 0] = cells[:, 0], cells[:, 1]
        if arm == 'veto':
            reject = (a < 4) & (start[:, 0] >= 0) & (cells[:, 0] == start[:, 0])
            if reject.any():
                b = a[reject] = order[reject, 1].astype(np.int8)
                _, other = forecast_branch(history[reject], b, lamps[reject], predict)
                cells = boards(other)
                selected[reject] = other
                path[reject, b, 0] = b
                cursors[reject, b, 0], goals[reject, b, 0] = cells[:, 0], cells[:, 1]
    else:
        path, cursors, goals, first = dream(history, lamps, predict, depth)
        values = None
        if arm == 'value':
            values = log['values'] = critic(policy, start, path, cursors, goals)
        a = choose(policy, start, path, cursors, goals, values)
        selected = first[ids, a]
    log.update(actions=a, results=selected, branches=path, cursors=cursors, goals=goals)
    return log


def play(arm, data, predict, critic=None):
    history = data['history'].copy()
    state = data['starts'].copy()
    n, steps = data['lights'].shape[:2]
    rows = dict(after=np.full((n, steps, 3), -1, np.int64), hit=np.zeros(n, np.int16))
    for t in range(steps):
        ids = np.flatnonzero(rows['hit'] == 0)
        if not len(ids):
            break
        lamps = data['lights'][ids, t]
        plan = decide(arm, history[ids], lamps, predict, critic)
        for key, value in plan.items():
            if not t:
                fill = -9 if key in ('cursors', 'goals') else -1 if key in ('actions', 'branches') else 0
                rows[key] = np.full((n, steps, *value.shape[1:]), fill, value.dtype)
            rows[key][ids, t] = value
        a = plan['actions']
        old = state[ids]
        rows['hit'][ids[(a == 4) & (old[:, 0] == old[:, 1])]] = t+1
        state[ids, 0] = [maze.move(s[0], command, s[2]) for s, command in zip(old, a, strict=True)]
        rows['after'][ids, t] = state[ids]
        real = np.stack([maze.frame(s, cmd, lamp) for s, cmd, lamp in zip(state[ids], a, lamps, strict=True)])
        issued = light(history[ids, -1], a, lamps)
        history[ids] = append(append(history[ids], issued), real)
    return rows


def score(data, rows):
    start, actions = data['starts'], rows['actions']
    after, optimal, hit, length, _ = trace(start, actions)
    np.testing.assert_array_equal(rows['after'], after, strict=True)
    np.testing.assert_array_equal(rows['hit'], hit, strict=True)
    active = actions >= 0
    old = np.concatenate((start[:, None], after[:, :-1]), 1)
    at = old[active]
    a = actions[active]
    result, success, wall = game.step(at, a)
    changed = result[:, 0] != at[:, 0]
    proposal = eight.actions(rows['policy'][active])
    alt, score_click, _ = game.step(at, proposal)
    moved = alt[:, 0] != at[:, 0]
    switch = a != proposal
    wallgrid = np.zeros_like(active)
    wallgrid[active] = wall
    repeats = wallgrid[:, :-1] & (actions[:, :-1] == actions[:, 1:])
    guesses = boards(rows['results'][active])
    exact = (result == guesses).all(-1) & ~success
    path, cursors, goals = (rows[k][active] for k in ('branches', 'cursors', 'goals'))
    take = np.arange(len(a))
    np.testing.assert_array_equal(path[take, a, 0], a)
    np.testing.assert_array_equal(cursors[take, a, 0], guesses[:, 0])
    np.testing.assert_array_equal(goals[take, a, 0], guesses[:, 1])
    chosen_win = signals(at, path, cursors, goals)[0][take, a]
    i, t = np.where(active)
    soon = (hit[i] > t) & (hit[i] <= t+path.shape[2])
    claims = chosen_win.any(-1)
    solved = hit > 0
    shortest = hit == length+1
    branches = (path[..., 0] >= 0).sum()
    counts = dict(solved=solved.sum(), shortest=shortest.sum(), decisions=len(a), optimal=optimal.sum(),
                  wall=wall.sum(), edge=((a < 4) & ~changed & ~wall).sum(),
                  miss=((a == 4) & ~success).sum(), repeats=repeats.sum(),
                  overrides=switch.sum(), legal_rejected=(switch & moved).sum(),
                  click_rejected=(switch & score_click).sum(),
                  rescued=(switch & ~(moved | score_click) & (changed | success)).sum(),
                  spoiled=(switch & (moved | score_click) & ~(changed | success)).sum(),
                  exact=exact.sum(), scored=(~success).sum(), forecasts=len(a)+branches*(2*path.shape[2]-1),
                  predicted_clicks=claims.sum(), realized_clicks=(claims & soon).sum(),
                  timed_out_stuck=wallgrid[:, -16:].all(1).sum())
    if (path[..., 0] >= 0).all():
        # Held starts never begin on the target. Check the original five first consequences.
        real = game.step(np.repeat(start, 5, axis=0), np.tile(np.arange(5), len(start)))[0]
        counts['first_centers'] = (rows['cursors'][:, 0, :, 0].ravel() == real[:, 0]).sum()
    return {k: int(v) for k, v in counts.items()}, dict(solved=solved, shortest=shortest)


def load(vision, parent):
    torch.use_deterministic_algorithms(True)
    codec, net = initial(vision, 'cuda')
    fixed = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    weights = np.load(pinned(parent/'demo/weights/1000000.npy', WEIGHTS), allow_pickle=False)
    vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())

    def predict(images):
        parts = torch.from_numpy(images).split(64)
        return np.concatenate([eight.forecast(codec, net, batch.cuda())[:, 0].cpu().numpy() for batch in parts])

    def check():
        check_base(codec, fixed)
        np.testing.assert_array_equal(parameters_to_vector(net.parameters()).cpu().numpy(), weights, strict=True)
    return predict, check


@torch.inference_mode()
def run(out, vision, parent, experiment):
    out.mkdir(parents=True, exist_ok=True)
    data = probes()
    with np.load(parent/'eval/probes.npz', allow_pickle=False) as z:
        for key, arr in data.items():
            np.testing.assert_array_equal(z[key], arr, strict=True)
    predict, check = load(vision, parent)
    arms = ARMS[experiment]
    report = dict(experiment=experiment, arms=list(arms), scores={}, paired={})
    for arm in arms:
        critic = None
        if arm == 'value':
            from mazevalue import read
            critic = read(out)
        rows = play(arm, data, predict, critic)
        check()
        if arm == 'greedy':
            with np.load(pinned(parent/'eval/1000000/predictions.npz', BASELINE), allow_pickle=False) as z:
                for k in ('actions', 'after', 'hit'):
                    np.testing.assert_array_equal(rows[k], z[k], strict=True)
        report['scores'][arm], flags = score(data, rows)
        if arm == arms[0]:
            initial_flags = flags
        else:
            report['paired'][arm] = {k:dict(gained=int((v & ~initial_flags[k]).sum()),
                                             lost=int((~v & initial_flags[k]).sum())) for k, v in flags.items()}
        print(arm, report['scores'][arm], flush=True)
        save(out/(arm+'.npz'), rows)
    archive(out/'summary.json', report, False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'vision', 'parent'):
        ap.add_argument('--'+key, type=Path, required=True)
    ap.add_argument('--experiment', choices=ARMS, type=int, required=True)
    run(**vars(ap.parse_args()))

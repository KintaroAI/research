"""Task 478. Independently replay emitted actions, supervised windows and fixed tests."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import eight_verify as check
import livemaze as live
import mazecursor_verify as world
from paired_check import readout
import paired_train as train
import paired_verify as test
from pairedbase import initial
from priming_audit import require
from ratecontrol_check import exact, manifest

STARTS = 'e0b99fd2e671b78b0d67dd983bb1c9bc20148345c9d4de56858148eb5d01469a'
TIMES = (0, 500, 3000, 6000, 12000)


def validate(plan, omitted):
    starts = plan['starts']
    require(check.digest(starts) == STARTS and starts.shape == (1334, 3), 'Changed ordered list')
    require(len(set(starts[:, 2])) == len(starts) and not omitted.intersection(starts[:, 2]),
            'Unexpected exposure to old layouts')
    exact(starts[1:, 0], starts[:-1, 1], 'next start')
    d, lengths = world.lengths(starts)
    lamps = check.lights(len(starts)*32, 47802, 4).reshape(len(starts), 32, 8, 8)
    exact(plan['lights'], lamps, 'per-game lamps')
    return d, lengths


def reconstruct(plan, data, forced=None):
    """Verify executed actions after any interventions, including timeout jumps."""
    actions = test.choose(data['policy'])
    if forced is not None:
        actions = np.where(forced >= 0, forced, actions)
    exact(data['actions'], actions, 'executed commands')
    before = data['before']
    actual, hit, wall = world.step(before, actions)
    exact(data['actual'], actual, 'attempted outcome')
    exact(data['hit'], hit, 'click')
    # Derive each deadline solely from preceding successful clicks and timeouts.
    ticks = np.arange(len(actions), dtype=np.int32)
    stop = hit.copy()
    begin = 0
    for i in range(len(actions)):
        if stop[i] or i == begin+31:
            stop[i] = True
            begin = i+1
    exact(data['timeout'], stop & ~hit, 'timeout')
    index = np.cumsum(stop, dtype=np.int32)-stop.astype(np.int32)
    schedule = np.r_[0, ticks[stop]+1]
    within = ticks-schedule[index]
    exact(data['game'], index, 'maze order')
    exact(data['step'], within, 'step index')
    after = actual.copy()
    after[stop] = plan['starts'][index[stop]+1]
    exact(data['after'], after, 'actual event after replacement')
    exact(before, np.vstack((plan['starts'][0], after[:-1])), 'continuous input')
    lights = plan['lights'][index, within]
    film = np.empty((len(actions)*2+24, 64, 64), np.uint8)
    film[:24] = world.render(before[:1], np.array([-1]), lights[:1])
    film[24::2] = world.render(before, actions, lights)
    film[25::2] = world.render(after, actions, lights)
    require(check.digest(film) == data['frames'].item(), 'Frame hash')
    digest = hashlib.sha256()
    for i in range(2*len(actions)):
        digest.update(film[i:i+24])
    require(digest.hexdigest() == data['histories'].item(), 'History alignment')
    return film, wall


def training(out, data, film):
    work = check.load(out/'learning.npz')
    labels = readout(np.zeros(12000, bool), data['hit'] | data['timeout'])
    exact(work['valid'], labels, 'prefix masks')
    exact(work['ticks'], np.array([17, 18, 22, 500, 516, 3000, 6000, 11500, 12000]), 'audit times')
    for tick, x in zip(work['ticks'], work['windows'], strict=True):
        exact(x, film[24+2*(tick-17):24+2*tick-1], 'paired update')
    loss = work['losses']
    require(loss.shape == (11984, 2) and np.isfinite(loss).all() and (loss >= 0).all(), 'Loss trace')
    for k in (516, 11500, 12000):
        state = check.load(out/f'demo/optimizer/{k}.npz')
        for key in ('weights', 'm', 'v'):
            values = state[key]
            require(values.shape == (2699200,) and values.dtype == np.float32 and np.isfinite(values).all(),
                    'Optimizer values')
        require(state['steps'] == 999984+k-16 and (state['v'] >= 0).all(), 'Adam age or variance')
        if k == 12000:
            exact(state['weights'], np.load(out/'demo/weights/1012000.npy'), 'last weights')
    print('Verified', len(labels), 'updates, supervised policy/result frames',
          labels.sum((0, 2)).tolist(), 'and immediate targets', labels[:, :, 0].sum(0).tolist(), flush=True)
    return labels, loss


def paired(prev, now):
    prior, current = set(np.flatnonzero(prev)), set(np.flatnonzero(now))
    return dict(gain=len(current-prior), lost=len(prior-current), both=len(prior & current),
                neither=len(now)-len(prior | current))


def readings(data, wall, distance, spans):
    a = data['actions']
    games = data['game']
    stop = data['hit'] | data['timeout']
    cursor = data['before'][:, 0]
    dest = data['actual'][:, 0]
    stalled = (dest == cursor) & ~data['hit']
    missed = stalled & (a == 4)
    repeat = np.zeros_like(stalled)
    repeat[1:] = (a[:-1] == a[1:]) & stalled[:-1] & stalled[1:] & ~stop[:-1]
    valid = ~stop
    correct = valid & (test.read(data['outcome']) == data['actual']).all(-1)
    optimal = data['hit'] | (distance[games, cursor] > distance[games, dest])
    end = np.flatnonzero(stop)+1
    durations = np.diff(np.r_[0, end])
    fastest = np.zeros_like(stop)
    fastest[stop] = data['hit'][stop] & (durations == spans[:len(end)]+1)
    flags = dict(clicks=data['hit'], timeouts=data['timeout'], shortest=fastest, optimal=optimal,
                 moved=cursor != dest, wall=wall, edge=stalled & ~missed & ~wall, misses=missed,
                 stalls=stalled, repeated=repeat, scored=valid, exact=correct,
                 changed=valid & (cursor != dest), changed_exact=correct & (cursor != dest),
                 wall_scored=valid & wall, wall_exact=correct & wall)

    def group(i, j):
        return dict(start=i+1, stop=j, commands=[int((a[i:j] == k).sum()) for k in range(5)],
                    **{k: int(np.count_nonzero(v[i:j])) for k, v in flags.items()})

    item = dict(**group(0, 12000), complete=len(end), unfinished_steps=int(12000-end[-1]),
                blocks=[group(i, i+1000) for i in range(0, 12000, 1000)])
    return item, (data['hit'][stop], fastest[stop], end)


def verify_held(out, vision, parent, rows):
    files = manifest(parent, live.PARENT)
    for name in ('eval/probes.npz', 'demo/weights/1000000.npy',
                 'eval/1000000/predictions.npz', 'eval/1000000/summary.json'):
        with (out/name).open('rb') as f:
            require(hashlib.file_digest(f, 'sha256').hexdigest() == files[name], 'Changed baseline '+name)
    starts = check.load(out/'eval/probes.npz')['starts']
    _, spans = world.lengths(starts)
    old = np.repeat(starts, 5, axis=0)
    a = np.tile(np.arange(5), len(starts))
    target, _, wall = world.step(old, a)
    moved = old[:, 0] != target[:, 0]
    for t in TIMES:
        u = 1000000+t
        test.verify(out, vision, u)
        path = out/f'eval/{u}'
        summary = json.loads((path/'summary.json').read_text())
        with np.load(path/'predictions.npz', allow_pickle=False) as z:
            hit = z['hit']
            right = (test.read(z['inserted'][:, :, 0]).reshape(-1, 3) == target).all(1)
        status = dict(wall=right[wall], moved=right[moved], missed=right[a == 4],
                      edge=right[(a < 4) & ~moved & ~wall], solved=hit > 0,
                      shortest=hit == spans+1, all_five=right.reshape(-1, 5).all(1))
        if t == 0:
            initial = status
        ok = all(status[k].sum() >= initial[k].sum()-len(initial[k])//50
                 for k in ('solved', 'shortest', 'wall'))
        play = summary['play']
        result = dict(updates=max(0, t-16), **{k: int(v.sum()) for k, v in status.items()},
                      paired={k: paired(initial[k], v) for k, v in status.items()}, retained=bool(ok),
                      stalls=play['stalls'], decisions=play['decisions'], exact=int(right.sum()),
                      own=summary['inserted']['own']['exact'], play_exact=play['exact'],
                      play_scored=play['scored'])
        require(result == rows[str(t)], 'Held summary mismatch '+str(t))


@torch.inference_mode()
def verify(out, parent, first, vision):
    prior = live.inherited(parent)
    omitted = live.excluded(first, parent)
    plan = check.load(out/'mazes.npz')
    distance, spans = validate(plan, omitted)
    config = json.loads((out/'config.json').read_text())
    expected = dict(parent=live.PARENT, first=live.parent_run.PARENT, seed=47801, vision=test.VISION,
                    n=12000, warm=16, params=2699200, lr=3e-5, weight=4, excluded=len(omitted), age=999984)
    require(all(config[k] == v for k, v in expected.items()), 'Training configuration')
    summary = json.loads((out/'summary.json').read_text())
    codec, model = initial(vision, 'cpu')
    games, actions = [], []
    prefix = {}
    for arm in ('Frozen', 'Learn'):
        data = check.load(out/f'{arm}.npz')
        require(data['actions'].shape == (12000,), 'Incomplete play')
        for key, array in data.items():
            if array.ndim:
                if arm == 'Frozen':
                    prefix[key] = array[:17].copy()
                elif key in ('policy', 'outcome'):
                    delta = np.abs(array[:17].astype(np.int16)-prefix[key])
                    require(delta.max() <= 1 and delta.mean() < .001, 'Pre-update forecast drift')
                    print('Pre-update', key, int(np.count_nonzero(delta)), 'of', delta.size,
                          'pixels differ, max', int(delta.max()), flush=True)
                else:
                    exact(prefix[key], array[:17], 'pre-update prefix '+key)
        actions.append(data['actions'])
        film, wall = reconstruct(plan, data)
        stats, outcomes = readings(data, wall, distance, spans)
        require(stats == summary['played'][arm], 'Live summary mismatch '+arm)
        games.append(outcomes)
        if arm == 'Learn':
            training(out, data, film)
        # Tick t's checkpoint predicts decision t+1, before any further update.
        for t in TIMES[:-1]:
            weights = np.load(out/f'demo/weights/{1000000+t}.npy') if arm == 'Learn' else prior['weights']
            i = 2*t
            inputs = np.stack((film[i:i+24], film[i+1:i+25]))
            forecast, _ = check.predict(codec, model, weights, inputs)
            check.close_pixels(forecast[:, 0], np.stack((data['policy'][t], data['outcome'][t])), arm)
        print(arm, 'checked all live states, input hashes, scores and sampled forecasts', flush=True)
    start, now = games
    count = min(len(start[0]), len(now[0]))
    result = dict(games=count, solved=paired(start[0][:count], now[0][:count]),
                  shortest=paired(start[1][:count], now[1][:count]),
                  decisions=[int(v[2][count-1]) for v in games])
    require(result == summary['paired'], 'Paired live counts')
    first_diff = next((i for i, (x, y) in enumerate(zip(*actions, strict=True), 1) if x != y), None)
    require(first_diff == summary['first_difference'] and (first_diff is None or first_diff >= 18),
            'Different policy onset')
    verify_held(out, vision, parent, summary['held'])
    print('All live scores, retained skills, paired changes and vm453 baseline verified', flush=True)


def replay(out, parent, first, vision):
    """Check GPU emissions and exact optimizer writes in two 500-update segments."""
    prior = live.inherited(parent)
    plan = live.schedule(live.excluded(first, parent))
    data = check.load(out/'Learn.npz')
    film, _ = reconstruct(plan, data)
    masks, losses = training(out, data, film)
    folder = out/'demo/optimizer'
    for begin in (16, 11500):
        state = prior if begin == 16 else check.load(folder/f'{begin}.npz')
        model = train.learner(vision, state)
        forecast = live.Predictor(model)
        changed = maximum = 0
        for i in range(begin, begin+500):
            history = film[2*i:2*i+25]
            for frames, key in ((history[:-1], 'policy'), (history[1:], 'outcome')):
                prediction = forecast(frames)
                error = np.abs(prediction.astype(np.int16)-data[key][i])
                changed += int(np.count_nonzero(error))
                maximum = max(maximum, int(error.max()))
                if key == 'policy':
                    require(test.choose(prediction) == data['actions'][i], 'Different executed command')
            inputs = torch.from_numpy(film[2*i-8:2*i+25])
            loss = model.pair(inputs, torch.from_numpy(masks[i-16]))
            exact(loss.cpu().numpy(), losses[i-16], 'training objective')
        saved = check.load(folder/f'{begin+500}.npz')
        for key, value in train.state_at(model, 1000000+begin+500-16).items():
            exact(value, saved[key], key)
        require(maximum <= 1 and changed < 4096, 'GPU forecast drift exceeds rounding tolerance')
        print('Replayed commands, losses, Adam state and weights for decisions', begin+1, 'to', begin+500,
              'forecast differences', changed, 'of', 1000*4096, 'pixels with max', maximum, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('verify', 'replay'))
    for name in ('out', 'parent', 'first', 'vision'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = vars(parser.parse_args())
    if args.pop('mode') == 'verify':
        verify(**args)
    else:
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            replay(**args)

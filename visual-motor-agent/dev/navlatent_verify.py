"""Task 488. Verify training separation, static transitions and open-loop forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array
from eight_verify import close_pixels
import mazecursor as game
import mazecursor_verify as maze
from navprobe_verify import neighbors, positions
from paired_verify import read
from pairedvision_verify import reference as probe_reference
from pairedbase import initial, VISION
from priming_audit import require
from randommoves import REFERENCE
from ratecontrol_check import exact, manifest, verified

DREAMS = '6a7e5d4b694173a93e68e1b11aa505d01b6b07fa0d200bd5579dd37a2727f7a3'
MODES = ('walk', 'wall', 'random')
DEPTHS = (1, 4, 8, 16, 32)


def disjoint(train, test):
    require(len(np.unique(train[:, 2])) == len(train), 'Repeated training layout')
    require(not np.intersect1d(train[:, 2], test[:, 2]).size, 'Open layout in training split')


def check_states(saved, starts):
    ids, states, d = positions(starts)
    exact(saved['starts'], starts, 'layout order')
    exact(saved['maze'], ids, 'maze index')
    exact(saved['states'], states, 'reachable states')
    exact(saved['truth'], d.astype(np.int64), 'distance')
    exact(saved['next'], neighbors(states, ids)[0], 'action targets')
    return ids, states


def one_step(states, predicted):
    old = np.repeat(states, 4, axis=0)
    actions = np.tile(np.arange(4), len(states))
    truth = roll(old, actions[:, None])[:, 0]
    moved = truth[:, 0] != old[:, 0]
    edge = np.asarray(game.ADJ)[old[:, 0], actions] == old[:, 0]
    good = (predicted.reshape(-1, 3) == truth).all(1)
    groups = dict(all=np.ones_like(good), moved=moved, wall=~(moved | edge), edge=edge)
    return {k: dict(n=int(sel.sum()), correct=int(good[sel].sum()), copy=int((~moved & sel).sum()))
            for k, sel in groups.items()}


def roll(starts, commands):
    """Replay the command stream for scoring only, independently of the predictions."""
    require(((commands >= 0) & (commands < 4)).all(), 'Expected directions')
    result = np.repeat(starts[:, None], commands.shape[1], axis=1)
    for i, (cell, _, walls) in enumerate(starts):
        for j, a in enumerate(commands[i]):
            cell = game.move(cell, a, walls)
            result[i, j, 0] = cell
    return result


def script_counts(starts, commands, forecast, teacher):
    truth = roll(starts, commands)
    same = (truth == starts[:, None]).all(2)
    correct = (truth == forecast).all(2)
    prior = (truth == teacher).all(2)
    return {str(h): dict(last=int(correct[:, h-1].sum()), intact=int(correct[:, :h].all(1).sum()),
                         teacher=int(prior[:, :h].all(1).sum()), copy=int(same[:, :h].all(1).sum()))
            for h in DEPTHS if h <= commands.shape[1]}


def compare(counts, observed, label):
    for key, row in counts.items():
        for field, number in row.items():
            require(observed[key][field] == number, f'Incorrect {label} {key} {field}')


def decode(codec, z):
    frames = torch.cat([codec.paint(batch[:, None])[:, 3] for batch in z.split(64)])
    return (255*frames).round().clamp(0, 255).byte().numpy()


def check_codec(codec, states, codes):
    """Repeat the unlit sprites independently. Recount the ceiling on all stored codes."""
    ids = np.linspace(0, len(states)-1, 192, dtype=int)
    pixels = maze.render(states[ids], np.full(len(ids), -1), np.zeros((len(ids), 8, 8), np.uint8))
    clips = torch.from_numpy(np.repeat(pixels[:, None], 4, axis=1))
    actual = torch.cat([codec.codes(batch)[:, 0] for batch in clips.split(32)])
    delta = (codes[ids]-actual).abs()
    require(delta.max() < .001 and delta.mean() < .0001, 'Unexpected open codes')
    total = 0
    for i in range(0, len(codes), 256):
        reconstructed = read(decode(codec, codes[i:i+256]))
        total += int((reconstructed == states[i:i+256]).all(1).sum())
    return total


def sample_steps(model, codec, codes, pixels):
    # Spread the sample over layouts and cover each action at each selected state.
    ids = np.linspace(0, len(codes)-1, 64, dtype=int)
    z = codes[ids].repeat_interleave(4, 0)
    forecast = model(z, torch.arange(4).repeat(len(ids)))
    error = close_pixels(decode(codec, forecast), pixels[ids].reshape(-1, 64, 64), 'single steps')
    print(len(z), 'sampled CPU transitions, largest gray-level difference', error, flush=True)


def trace(model, codec, codes, commands, pixels, mode):
    """Do not feed the rendered forecasts or actual outcomes back into the path."""
    ids = np.linspace(0, len(codes)-1, 16, dtype=int)
    state = codes[ids]
    predicted = []
    for a in torch.from_numpy(commands[ids]).long().T:
        state = model(state, a)
        predicted.append(state)
    images = decode(codec, torch.cat(predicted)).reshape(len(predicted), len(ids), 64, 64).swapaxes(0, 1)
    delta = np.abs(images.astype(np.int16)-pixels[ids])
    require(delta.max() <= 2 and delta.mean() < .05, 'Unexpected trajectory drift')
    print(mode, len(ids), 'sampled 32-step CPU paths, max and mean absolute pixel differences',
          delta.max(), float(delta.mean()), flush=True)


@torch.inference_mode()
def verify(out, vision, reference, dreams):
    from navlatent import Dynamics

    report = json.loads((out/'summary.json').read_text())
    config = json.loads((out/'config.json').read_text())
    expected = dict(steps=4000, seed=48801, batch=192, count=1024,
                    vision=VISION, reference=REFERENCE, dreams=DREAMS)
    require(all(config[k] == value for k, value in expected.items()), 'Unexpected training configuration')
    with np.load(out/'training.npz', allow_pickle=False) as loss:
        terms = array(loss['terms'], (expected['steps'],), np.float32, 'training losses')
    require(np.isfinite(terms).all() and (terms >= 0).all(), 'Invalid loss trace')
    starts, _, _ = probe_reference()
    path = verified(reference, manifest(reference, REFERENCE), 'mazes.npz')
    with np.load(path, allow_pickle=False) as z:
        training = z['starts'][:1024]
    disjoint(training, starts)
    with np.load(out/'train.npz', allow_pickle=False) as train:
        _, train_states = check_states(train, training)
    with np.load(out/'open.npz', allow_pickle=False) as data:
        ids, states = check_states(data, starts)
        codes = torch.from_numpy(array(data['codes'], (len(states), 64, 4, 4), np.float32, 'codes'))
        pixels = array(data['pixels'], (len(states), 4, 64, 64), np.uint8, 'UDLR forecasts')
    require(torch.isfinite(codes).all(), 'Nonfinite code')
    print('Validated disjoint training and open sets:', len(train_states), len(states), 'states', flush=True)
    codec, _ = initial(vision, 'cpu')
    model = Dynamics()
    model.load_state_dict(torch.load(out/'model.pt', weights_only=True, map_location='cpu'))
    model.eval().requires_grad_(False)
    require(sum(p.numel() for p in model.parameters()) == config['params'], 'Parameter count')
    sample_steps(model, codec, codes, pixels)
    compare(one_step(states, read(pixels)), report['one'], 'one step')
    del pixels
    files = manifest(dreams, DREAMS)
    with np.load(verified(dreams, files, 'eval/probes.npz'), allow_pickle=False) as z:
        exact(z['starts'], starts, 'vm469 open starts')
        scripts = {mode: z[mode] for mode in MODES}
    start_codes = codes[(states == starts[ids]).all(1)]
    require(len(start_codes) == len(starts), 'Expected one initial code per maze')
    for mode, commands in scripts.items():
        with np.load(out/(mode+'.npz'), allow_pickle=False) as z:
            exact(z['actions'], commands, 'open script '+mode)
            pixels = array(z['pixels'], (len(starts), 32, 64, 64), np.uint8, mode)
        trace(model, codec, start_codes, commands, pixels, mode)
        path = verified(dreams, files, f'eval/Teacher/12000/{mode}.npz')
        with np.load(path, allow_pickle=False) as prior:
            exact(prior['actions'], commands, 'vm469 commands')
            teacher = read(prior['results'])
        compare(script_counts(starts, commands, read(pixels), teacher), report['scripts'][mode], mode)
    ceiling = check_codec(codec, states, codes)
    require(ceiling == report['ceiling'] == len(states), 'Imperfect static reconstruction ceiling')
    print('Verified 192 CPU encodings,', ceiling, 'fourth-slot reconstructions, all one-step and script scores.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision', 'reference', 'dreams'):
        parser.add_argument('--'+name, type=Path, required=True)
    verify(**vars(parser.parse_args()))

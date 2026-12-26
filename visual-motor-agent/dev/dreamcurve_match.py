"""Cross-check new dreams against independently archived short and long forecasts."""
import argparse
from pathlib import Path

import numpy as np

import dreamcurve as run
from priming_audit import require
from ratecontrol_check import exact, manifest, verified


def compare_short(folder, short):
    """Match every opening to the earlier evaluation of all five actions."""
    inserted = short['inserted'][:, :, 0]
    for mode in run.MODES:
        with np.load(folder/(mode+'.npz'), allow_pickle=False) as frames:
            exact(frames['weights_sha256'], short['weights_sha256'], 'snapshot mismatch')
            action = frames['actions'][:, 0]
            require(((action >= 0) & (action < 5)).all(), 'Missing opening')
            results = frames['results']
            exact(results[:, 0], inserted[np.arange(len(action)), action], 'initial board '+mode)
            if mode in ('walk', 'reverse'):
                exact(results[:, :4], short['dream'], 'supplied movements')
            elif mode == 'free':
                exact(frames['policy'][:, :4], short['free_policy'], 'dreamed commands')
                exact(results[:, :4], short['free'], 'dreamed boards')


def compare_original(folder, baseline):
    files = manifest(baseline, run.BASELINE)
    for mode in ('walk', 'wall', 'free'):
        with np.load(verified(baseline, files, f'eval/1000000/{mode}.npz'), allow_pickle=False) as old, \
                np.load(folder/(mode+'.npz'), allow_pickle=False) as new:
            require(set(old) == set(new), 'Different vm454 fields')
            for name in old:
                exact(new[name], old[name], 'vm454 '+mode+' '+name)
    print('Matched all vm454 original long forecasts and history hashes')


def check(out, previous, continued, baseline, vision):
    root = out/'eval'
    for arm, tick in run.MODELS:
        source, files, prefix, clock = run.source(previous, continued, arm, tick)
        folder = root/arm/str(tick)
        short = verified(source, files, prefix+'eval/'+clock+'/predictions.npz')
        with np.load(short, allow_pickle=False) as stored:
            compare_short(folder, stored)
        print(arm, tick, 'matched the archived openers and four-step dreams', flush=True)
    compare_original(root/'Original/0', baseline)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'previous', 'continued', 'baseline', 'vision'):
        parser.add_argument('--'+key, type=Path, required=True)
    check(**vars(parser.parse_args()))

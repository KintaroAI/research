"""Task 468. Repeat vm452's open evaluation and separate wall contacts from edges."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
import mazecursor_verify as game
import paired_contacts
import paired_contrast
import paired_eval as base
import paired_response
import paired_verify
from priming_audit import require
from ratecontrol_check import manifest
from wallpair_train import PARENT, START, TICKS


def matched(before, now):
    require(before.shape == now.shape and before.dtype == now.dtype == bool, 'Expected paired booleans')
    return dict(gain=int((now & ~before).sum()), lost=int((before & ~now).sum()),
                both=int((before & now).sum()), neither=int((~before & ~now).sum()))


def repeats(start, after, actions, predictions):
    """Count a repeat only if the previous step also hit that wall from the same position."""
    old = np.concatenate((start[:, None], after[:, :-1]), axis=1)
    active = actions >= 0
    actual, _, wall = game.step(old[active], actions[active])
    np.testing.assert_array_equal(actual, after[active])
    kind = np.zeros_like(active)
    kind[active] = wall
    correct = np.zeros_like(active)
    correct[active] = (predictions == actual).all(-1)
    opportunity = kind[:, :-1] & active[:, 1:]
    same = opportunity & (actions[:, :-1] == actions[:, 1:])
    require(not (same & ~kind[:, 1:]).any(), 'Changed board after blocked move')
    return dict(games=int(kind.any(1).sum()), opportunities=int(opportunity.sum()),
                same=int(same.sum()), result_correct=int((same & correct[:, 1:]).sum()),
                terminal=int(kind[:, -1].sum()), last16=int(kind[:, -16:].all(1).sum()))


def indicators(starts, inserted, hit):
    """The same 1,440 forced commands for both checkpoints. Never include the lamp in board scoring."""
    old = np.repeat(starts, 5, axis=0)
    actions = np.tile(np.arange(5), len(starts))
    actual, _, wall = game.step(old, actions)
    moved = actual[:, 0] != old[:, 0]
    edge = ~wall & ~moved & (actions != 4)
    guess = base.boards(inserted[:, :, 0]).reshape(-1, 3)
    exact = (guess == actual).all(-1)
    masks = dict(wall=wall, moved=moved, edge=edge, missed=actions == 4)
    status = {label: exact[mask] for label, mask in masks.items()}
    status.update(all_five=exact.reshape(-1, 5).all(1), solved=hit > 0)
    cursor = guess[wall, 0]
    good = cursor == old[wall, 0]
    read = dict(missing=int((cursor == -1).sum()), multiple=int((cursor == -2).sum()),
                tie=int((cursor == -3).sum()), displaced=int(((cursor >= 0) & ~good).sum()),
                stayed=int(good.sum()))
    require(sum(read.values()) == wall.sum(), 'Invalid wall breakdown')
    return status, read


def contacts(out, tick):
    folder = out/'eval'
    root = folder/str(tick)
    with np.load(folder/'probes.npz', allow_pickle=False) as f:
        starts = f['starts']
    with np.load(root/'predictions.npz', allow_pickle=False) as z:
        inserted = z['inserted']
        status, wall = indicators(starts, inserted, z['hit'])
        old = np.repeat(starts, 5, axis=0)
        a = np.tile(np.arange(5), len(starts))
        tests = paired_contacts.counts(old, a, base.boards(inserted[:, :, 0]).reshape(-1, 3))
        fixed = np.repeat(base.boards(z['policy'][:, 1]), 5, axis=0)
        pre = paired_contacts.counts(old, a, fixed)
        actions, after = z['actions'], z['after']
        active = actions >= 0
        live = base.boards(z['live'][active])
        play = paired_contacts.counts(np.concatenate((starts[:, None], after[:, :-1]), 1)[active],
                                      actions[active], live)
        repeated = repeats(starts, after, actions, live)
    if tick == START:
        origin = status
    else:
        with np.load(folder/str(START)/'predictions.npz', allow_pickle=False) as z:
            origin, _ = indicators(starts, z['inserted'], z['hit'])
    changes = {key: matched(origin[key], values) for key, values in status.items()}
    s = json.loads((root/'summary.json').read_text())
    require(tests['wall'][1] == 387 and tests['edge'][1] == 203 and tests['moved'][1] == 562
            and tests['wall'][0]+tests['edge'][0] == s['inserted']['blocked']['exact']
            and play['wall'][1]+play['edge'][1] == s['play']['blocked']
            and play['wall'][0]+play['edge'][0] == s['play']['blocked_exact'], 'Contact totals')
    for k in ('wall', 'edge', 'moved', 'missed'):
        require(tests[k] == [int(status[k].sum()), len(status[k])], 'Contact class mismatch')
    record = dict(inserted=tests, played=play, repeats=repeated, pre=pre,
                  cursor_on_wall=wall, paired=changes)
    archive(root/'contacts.json', record, False)
    print(tick, 'wall', tests['wall'], 'edge', tests['edge'], 'moved', tests['moved'],
          'live walls', play['wall'], 'repeats', repeated, flush=True)


def compare(out, parent):
    files = manifest(parent, PARENT)
    for name in ('eval/probes.npz', 'demo/weights/500000.npy',
                 *(f'eval/500000/{key}' for key in ('summary.json', 'contrast.json', 'response.json',
                                                     'predictions.npz'))):
        with (out/name).open('rb') as file:
            require(hashlib.file_digest(file, 'sha256').hexdigest() == files[name], f'Changed baseline {name}')
    print('Matched vm452 500k probes, predictor, images and scores byte for byte')
    grouped = {}
    for t in TICKS:
        root = out/f'eval/{t}'
        s = json.loads((root/'summary.json').read_text())
        record = json.loads((root/'contacts.json').read_text())
        wall, moved = (record['inserted'][k] for k in ('wall', 'moved'))
        require(sum(record['paired']['wall'].values()) == 387, 'Wall pairing')
        grouped[str(t)] = dict(**record, clicks=s['play']['clicks'], all_five=s['all_five'],
                               meets_goal=bool(wall[0]*2 > wall[1] and moved[0]*5 >= moved[1]*4))
    archive(out/'contacts.json', grouped, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('eval', 'verify', 'contacts'))
    for name in ('out', 'vision', 'parent'):
        parser.add_argument('--'+name, type=Path, required=name != 'parent')
    parser.add_argument('--tick', type=int, choices=TICKS)
    args = parser.parse_args()
    if args.task == 'contacts':
        compare(args.out, args.parent)
    else:
        for t in (TICKS if args.tick is None else (args.tick,)):
            if args.task == 'eval':
                base.evaluate(args.out, args.vision, t)
            else:
                paired_verify.verify(args.out, args.vision, t)
                paired_response.measure(args.out, t)
                paired_contrast.run(args.out, t)
                contacts(args.out, t)

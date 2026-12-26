"""Task 466. Retest exactly vm450's held inputs after training vision on paired commands."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import eight
from mazecursor_eval import decode
from pairedvision import compare, reconstruct
from priming_audit import require

REFERENCE = '02b7d1a5185b5aace38f4186b9817bbedd951670a692eebd117d52d111b28c03'


def load(vision, weights):
    codec, _ = eight.initial(vision, 'cuda')
    data = torch.load(weights, map_location="cpu", weights_only=True)
    codec.load_state_dict(data.pop('state'))
    require(data == dict(arm='Paired', tick=20000, source=eight.VISION,
                         model=codec.cfg), "Unexpected vision metadata")
    return codec


def run(out, vision, baseline):
    ref = baseline/'vision.npz'
    require(hashlib.sha256(ref.read_bytes()).hexdigest() == REFERENCE, 'Expected vm450 test cases')
    with np.load(ref, allow_pickle=False) as z:
        raw, tail, hist, starts = (z[k] for k in ('raw', 'tail', 'history', 'starts'))
    weights = out/'vision_20000.pt'
    codec = load(vision, weights)
    history_read = reconstruct(codec, hist)
    aligned = reconstruct(codec, raw)
    prior = np.repeat(hist[:, None, -3:], 5, axis=1)
    shifted = reconstruct(codec, np.concatenate((prior, raw, tail[:, :, None]), axis=2))[:, :, 3:11].copy()
    commands, states = eight.actions(raw), decode(raw)
    summary = dict(history=compare(history_read, eight.actions(hist), decode(hist)))
    for name, pixels in [('aligned', aligned), ('shifted', shifted)]:
        summary[name] = compare(pixels, commands, states)
    summary['pass'] = all(summary[k]['first'] >= .99*len(hist)*5 for k in ('aligned', 'shifted'))
    summary['vision'] = hashlib.sha256(weights.read_bytes()).hexdigest()
    np.savez_compressed(out/'vision.npz', raw=raw, tail=tail, aligned=aligned, shifted=shifted,
                        history=hist, history_read=history_read, starts=starts)
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision', 'baseline'):
        args.add_argument('--'+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    run(**vars(args.parse_args()))

"""Task 468. Recreate the new stream and both optimizer boundaries for the wall run."""
import argparse
from pathlib import Path

import numpy as np
import torch

from eight_verify import load
from paired_check import segment
from paired_train import learner, state_at
import wallpair_train as wall


def replay(out, vision, parent):
    start, history = wall.source(parent)
    new = wall.generate(history['after'][-1])
    folder = out/'demo'
    with np.load(folder/'stream.npz', allow_pickle=False) as z:
        for k in new:
            np.testing.assert_array_equal(new[k], z[k], strict=True, err_msg=k)
    print('Matched the entire wall stream, forced actions and lights', flush=True)
    stream = wall.join(history, new)
    for tick in (wall.START, wall.STOP-500):
        offset = tick-wall.START
        state = start if not offset else load(folder/f'optimizer/{tick}.npz')
        model = learner(vision, state)
        frames, labels = (torch.from_numpy(a).cuda() for a in segment(stream, offset, 500))
        values = torch.empty((500, 2), device='cuda')
        for i in range(500):
            values[i].copy_(model.pair(frames[2*i:2*i+33], labels[i]))
        losses = np.load(folder/'losses.npy', allow_pickle=False)
        np.testing.assert_array_equal(values.cpu().numpy(), losses[offset:offset+500], strict=True)
        saved = load(folder/f'optimizer/{tick+500}.npz')
        for key, data in state_at(model, tick+500).items():
            np.testing.assert_array_equal(data, saved[key], strict=True, err_msg=key)
        print('Matched losses, predictor, Adam moments and ages', tick+1, 'through', tick+500, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'parent', 'vision'):
        parser.add_argument('--'+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        replay(**vars(parser.parse_args()))

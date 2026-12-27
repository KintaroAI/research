"""Recompute all 128 final test losses per excerpt from F101 checkpoint weights."""
import argparse
from pathlib import Path

import numpy as np
import torch

import tiny_experts as te


def verify(out, order):
    te.configure()
    folder = out / order
    with np.load(out / 'data.npz') as data:
        rows = torch.tensor(data['test'], dtype=torch.long, device='cuda')
    model = te.Model(200, 0, 2701).cuda().eval()
    for name in ('pair', 'tree', 'flat', 'twins'):
        state = torch.load(folder / (name + '.pt'), weights_only=True, map_location='cpu')
        with np.load(folder / (name + '.npz')) as log:
            reference = log['test'][-1]
        assert len(state) == reference.shape[-1]
        for i, learner in enumerate(state):
            model.load_state_dict(learner['model'])
            with torch.inference_mode():
                observed = []
                for batch in rows.split(32):
                    logits, _ = model(batch[:, :-1])
                    y = torch.nn.functional.cross_entropy(logits.reshape(-1, 256),
                                                          batch[:, 1:].reshape(-1), reduction='none')
                    observed.append(y.view(len(batch), -1))
                np.testing.assert_array_equal(torch.cat(observed).cpu().numpy(), reference[:, :, i])
        print(order, name, reference.size, 'final GPU losses matched exactly')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('order', choices=['SG', 'GS'])
    args = parser.parse_args()
    verify(args.out, args.order)

"""C54 post-run diagnostic. Count missed opportunities and read frozen class errors."""
import argparse
import json
from pathlib import Path

import torch

from verify_cell_curiosity import scenes


def inspect(row, report):
    seed = row['seed']
    assert seed == report['seed']
    x, y = scenes(seed)
    for name, trace in row['runs'].items():
        for side, cells in enumerate(trace['states']['64']):
            # Only this retrospective analysis identifies the classes of skipped inputs.
            offered = y[:512, side].reshape(64, 8)
            answers = torch.tensor([step['answers'][side] for step in trace['steps']])
            selected = [step['chosen'][side] for step in trace['steps']]
            assert torch.equal(offered[range(64), selected], answers)
            favorite = [step['local'][side] for step in trace['steps']]
            preferred = offered[range(64), favorite]
            scores = torch.tensor([step['scores'][side] for step in trace['steps']],
                                  dtype=torch.float64)
            assert scores.argmax(1).tolist() == favorite
            targets = y[512:, side]
            forecasts = []
            for state in cells:
                prototypes = torch.tensor(state['prototypes'])
                counts = torch.tensor(state['counts'], dtype=torch.float64)
                nearest = torch.softmax((x[512:, side] @ prototypes.T)/.3, dim=1).argmax(dim=1)
                votes = counts[nearest]
                forecasts.append(votes/votes.sum(dim=1, keepdim=True))
            group = torch.stack(forecasts).mean(dim=0)
            correct = group.argmax(dim=1) == targets
            actual = report['runs'][name]['64']['local_accuracy'][side]
            assert correct.double().mean().item() == actual
            print(seed, name, ('left', 'right')[side])
            for label in range(4):
                hits = answers == label
                idx = targets == label
                print(label, 'offered', int((offered == label).sum()), 'in batches',
                      int((offered == label).any(dim=1).sum()),
                      'local favorite', int((preferred == label).sum()),
                      'mean score', round(scores[offered == label].mean().item(), 6),
                      'chosen', int(hits.sum()),
                      'first', int(hits.nonzero()[0].item())+1 if hits.any() else None,
                      'test correct', int(correct[idx].sum()), 'of', int(idx.sum()),
                      'mean true class probability', round(group[idx, label].mean().item(), 6))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    folder = parser.parse_args().out
    torch.set_num_threads(1)
    evidence = json.loads((folder/'evidence.json').read_bytes())
    summary = json.loads((folder/'summary.json').read_bytes())
    for row, report in zip(evidence, summary, strict=True):
        inspect(row, report)

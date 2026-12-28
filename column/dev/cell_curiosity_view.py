"""Build the offline C54 viewer and checksums from the recorded trajectories."""
import hashlib
import json
from pathlib import Path
import sys

import torch

from benchmark_receptive import make_conjunction_data
from cell_curiosity import BATCH, CLASSES, Group, SEEDS, STEPS, WIDTH


def annotate(run, scenes):
    """Recover which prototypes forecast each candidate, including unchosen ones.

    Follow the recorded requests and private feedback. The updated prototype
    can differ from the forecasting prototype when the cell recruits a unit.
    """
    groups = [Group(), Group()]
    for side, group in enumerate(groups):
        initial = run['states']['0'][side]
        for cell, state in zip(group.cells, initial, strict=True):
            cell.prototypes = torch.tensor(state['prototypes'])
            cell.usage = torch.tensor(state['usage'])
        group.counts = torch.tensor([s['counts'] for s in initial], dtype=torch.float64)

    for i, step in enumerate(run['steps']):
        step['matches'] = []
        step['counts'] = []
        for side, group in enumerate(groups):
            field = scenes[i, :, side]
            view = group.preview(field)
            step['matches'].append(view.responses.argmax(-1).tolist())
            step['counts'].append(group.counts.long().tolist())
            pick = step['chosen'][side]
            if (view.scores.tolist() != step['scores'][side] or
                    view.prediction[pick].tolist() != step['predictions'][side]):
                raise ValueError(f'Forecast mismatch at step {i+1}, side {side}')
            winners = group.observe(field[pick], view.responses[:, pick], step['answers'][side])
            if winners != step['winners'][side]:
                raise ValueError(f'Update mismatch at step {i+1}, side {side}')
            checkpoint = run['states'].get(str(i+1))
            if checkpoint and group.state() != checkpoint[side]:
                raise ValueError(f'State mismatch at step {i+1}, side {side}')
    return run['steps']


def page(folder):
    torch.set_num_threads(1)
    summary = json.loads((folder/'summary.json').read_bytes())
    evidence = json.loads((folder/'evidence.json').read_bytes())
    if any(tuple(row['seed'] for row in rows) != SEEDS for rows in (summary, evidence)):
        raise ValueError('Expected seeds 42 and 43 in both files')
    for row, archive in zip(summary, evidence):
        # The first 512 scenes are practice. No need to generate the test set.
        scenes, _, _ = make_conjunction_data(STEPS*BATCH, n_inputs=2*WIDTH, n_features=2,
                                             n_values=CLASSES, noise=.2, seed=row['seed'])
        batches = torch.from_numpy(scenes).reshape(STEPS, BATCH, 2, WIDTH)
        row['practice'] = {name: annotate(archive['runs'][name], batches)
                           for name in row['runs']}
    data = json.dumps(summary, allow_nan=False, separators=(',', ':'))
    template = Path(__file__).with_suffix('.html.in').read_text()
    (folder/'comparison.html').write_text(template.replace('C54_DATA', data.replace('<', r'\u003c')))
    lines = []
    for name in ('evidence.json', 'summary.json', 'comparison.html'):
        with (folder/name).open('rb') as f:
            lines.append(f'{hashlib.file_digest(f, "sha256").hexdigest()}  {name}\n')
    (folder/'SHA256SUMS').write_text(''.join(lines))


if __name__ == '__main__':
    page(Path(sys.argv[1]))

"""Build a self-contained F00046 viewer from the scored streams and independent audit."""
import json
from pathlib import Path

import numpy as np


def examples(data):
    # Earliest eligible events in each class, separated by a full displayed span.
    streams = {}
    kinds = {'change': data['switch'], 'repeat': data['splice'] & ~data['switch'],
             'conflict': data['group'] == 4}
    for k, events in kinds.items():
        items = []
        last = -48
        for idx in np.flatnonzero(events):
            i = int(idx)
            if i < 16 or i+32 > len(events) or i-last < 48:
                continue
            last = i
            sl = slice(i-16, i+32)
            row = dict(at=i+9, raw=data['raw'][i-16:i+40].tobytes().decode())
            for name in ('label', 'intact', 'group', 'Pair_prior', 'Hybrid_prior',
                         'Pair', 'Hybrid', 'G4', 'S4', 'Counts'):
                row[name] = data[name][sl].round(6).tolist() if data[name].dtype.kind == 'f' else data[name][sl].tolist()
            assert len(row['raw']) == 56
            items.append(row)
            if len(items) == 8:
                break
        assert items
        streams[k] = items
    return streams


def page(out):
    cases = json.loads((out/'summary.json').read_text())['cases']
    audit = json.loads((out/'audit.json').read_text())
    for key, case in cases.items():
        with np.load(out/f'{key}.npz', allow_pickle=False) as archive:
            case['samples'] = examples(dict(archive))
        case['seams'] = audit[key]['post_hoc_all_sources']
    template = Path(__file__).with_name('endings.html.in').read_text()
    body = json.dumps(cases, separators=(',', ':'), allow_nan=False)
    assert '</' not in body
    (out / 'comparison.html').write_text(template.replace('/*CASES*/', body))

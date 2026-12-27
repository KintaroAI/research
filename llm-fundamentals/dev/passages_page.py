"""F00050 offline explorer. Reconstruct each shown branch from the original counts."""
import json
from pathlib import Path

import numpy as np

import suffix_tree as st


def examples(d, tree):
    # Display the first eight complete windows, selected without using outcomes.
    indices = np.flatnonzero(d['switch'])
    indices = indices[(indices >= 8) & (indices+24 <= len(d['switch']))][:8]
    positions = indices[:, None] + np.arange(-8, 24)
    rows = st.samples(d['raw'].tobytes())[positions.ravel()]
    branches = []
    p = np.full(len(rows), 1/27)
    q = p.copy()
    for depth in range(9):
        total, distinct, count = st.read(tree.levels[depth], st.code(rows, depth), rows[:, 8])
        branches.append(np.column_stack((total, distinct, count)).astype(np.int64))
        p = st.interpolate(p, total, distinct, count)
        q = st.interpolate(q, total, 8*distinct, count)
    np.testing.assert_allclose(-np.log2(p), d['D'][positions.ravel()], rtol=0, atol=1e-12)
    np.testing.assert_allclose(-np.log2(q), d['8D'][positions.ravel()], rtol=0, atol=1e-12)
    terms = np.stack(branches, axis=1).reshape(len(indices), 32, 9, 3)
    result = []
    for j, (event, idx) in enumerate(zip(indices, positions)):
        sample = dict(position=int(event+9), text=d['raw'][event-8:event+32].tobytes().decode(),
                      terms=terms[j].tolist(), source=d['label'][idx].tolist(),
                      history=d['history'][idx].tolist())
        for name in ('D', '8D', 'Pair', 'Hybrid', 'Joint256', 'Joint27'):
            sample[name] = d[name][idx].tolist()
        result.append(sample)
    return result


def page(out, tree):
    report = json.loads((out/'summary.json').read_text())
    for stage, cases in report['cases'].items():
        for key, group in cases.items():
            if '-' in key:
                with np.load(out/f'{stage}-{key}.npz', allow_pickle=False) as data:
                    group['samples'] = examples(dict(data), tree)
    data = json.dumps(dict(cases=report['cases'], decision=report['decision']),
                      separators=(',', ':'), allow_nan=False)
    assert '</' not in data
    html = Path(__file__).with_name('passages.html.in').read_text()
    (out/'comparison.html').write_text(html.replace('/*REPORT*/', data))

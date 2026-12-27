"""F00052 self-contained comparison. Include every actual switch in both schedules."""
import json
from pathlib import Path

import numpy as np


def windows(d):
    centers = d['cuts']
    offsets = centers[:, None] + np.arange(-8, 16)
    assert offsets.min() >= 8 and offsets.max() < len(d['raw'])
    assert np.diff(centers).min() >= 16
    keep = ('Tree', 'Joint27', 'Quarter', 'Filter', 'Half', 'prior')
    seq = np.stack([d[k][offsets-8] for k in keep], axis=2)
    np.testing.assert_allclose(np.exp2(-seq[:, :, 2]),
                               .75*np.exp2(-seq[:, :, 0]) + .25*np.exp2(-seq[:, :, 1]),
                               atol=1e-12, rtol=0)
    raw = d['raw'].tobytes()
    return [dict(at=int(pos+1), next=int(d['labels'][pos]),
                 text=raw[pos-16:pos+16].decode(), scores=v.round(8).tolist())
            for pos, v in zip(centers, seq)]


def page(out):
    report = json.loads((out/'summary.json').read_text())
    for stage, streams in report['cases'].items():
        for key, case in streams.items():
            if 'cuts' in case:
                with np.load(out/f'{stage}-{key}.npz', allow_pickle=False) as archive:
                    case['events'] = windows(archive)
                assert len(case['events']) == case['cuts']['changes']
    encoded = json.dumps(report, separators=(',', ':'), allow_nan=False)
    assert '</' not in encoded
    html = Path(__file__).with_name('share.html.in').read_text()
    (out/'comparison.html').write_text(html.replace('/*REPORT*/', encoded))

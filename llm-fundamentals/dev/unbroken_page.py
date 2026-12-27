"""F00047 interactive comparison of a fixed slice of all three tests."""
import json
from pathlib import Path
import numpy as np


def render(a):
    report = json.loads((a.out/'summary.json').read_text())
    example = {}
    for scale,cases in report['cases'].items():
        example[scale] = {}
        for first,case in cases.items():
            sample = {}
            for version in case:
                name = f'{scale}-{first}'
                path = a.prior/(name+'.npz') if version=='both' else a.out/f'{name}-{version}.npz'
                with np.load(path) as r:
                    sample[version] = dict(cut=(~r['intact'][:2048]).astype(int).tolist(),
                                           gap=(r['Hybrid'][:2048]-r['Pair'][:2048]).round(4).tolist(),
                                           source=r['label'][:2048].tolist())
            example[scale][first]=sample
    report['example'] = example
    body = Path(__file__).with_suffix('.html.in').read_text()
    (a.out/'comparison.html').write_text(body.replace('__DATA__',json.dumps(report,separators=(',',':'))))

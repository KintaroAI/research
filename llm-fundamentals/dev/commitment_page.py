"""Portable F114 result viewer, with per-target counts derived directly from the decision archive."""
from pathlib import Path
import json
import sys

import numpy as np


def bundle(out):
    report = json.loads((out/'summary.json').read_bytes())
    with np.load(out/'answers.npz') as saved:
        for order,arms in report['cases'].items():
            for arm,record in arms.items():
                for part,methods in record['sets'].items():
                    times = saved[f'{order}_{arm}_{part}_d']
                    for m,(name,row) in enumerate(methods.items()):
                        if m<4:
                            continue
                        cursor = 0
                        sizes = {'All':times.shape[1],**{k:r['n'] for k,r in row['groups'].items()}}
                        row['dual'] = {}
                        for k,n in sizes.items():
                            x = times[m,cursor:cursor+n]
                            counts = np.bincount(x,minlength=97)[1:]
                            assert counts.sum()==n
                            row['dual'][k] = counts[::-1].cumsum()[::-1].tolist()
                            assert sum(row['dual'][k])==int(x.sum())
                            if k!='All':
                                cursor += n
    data = json.dumps(report,separators=(',',':'),allow_nan=False)
    template = Path(__file__).with_suffix('.html.in').read_text()
    assert '<' not in data and template.count('BUNDLE_HERE')==1
    dest = out/'comparison.html'
    dest.write_text(template.replace('BUNDLE_HERE',data))
    print('F114 offline comparison',dest.stat().st_size,'bytes')


if __name__=='__main__':
    bundle(Path(sys.argv[1]))

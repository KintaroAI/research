"""Portable F113 viewer. Embed all plots and tables, with no external requests."""
from pathlib import Path
import json
import sys
import numpy as np
from protect_score import original, HISTORY, CLOCK, N, DURATION


def page(out):
    data = json.loads((out/'summary.json').read_text())['cases']
    for name,case in data.items():
        with np.load(out/name/'train.npz') as z:
            ids = original(z)[0]
        # Rolling counts at the alarm boundary and both stream boundaries.
        sums = np.vstack([np.zeros((1,4),int),(ids[:,None]==np.arange(4)).cumsum(0)])
        offset = case['offset']
        hits = case['active']['Recent']
        series = {}
        for label,center in (('change',offset),('return',offset+DURATION),('alarm',hits)):
            if center is None:
                continue
            dates = np.arange(max(0,center-64),min(N,center+128)+1)
            i = dates+HISTORY
            series[label] = dict(center=center,start=int(dates[0]),new=(sums[i]-sums[i-32]).tolist(),
                                 past=(sums[i-32]-sums[i-HISTORY]).tolist())
        case['history'] = series
    template = Path(__file__).with_suffix('.html.in').read_text()
    encoded = json.dumps(data,allow_nan=False,separators=(',',':'))
    (out/'comparison.html').write_text(template.replace('__DATA__',encoded))


if __name__=='__main__':
    page(Path(sys.argv[1]))

"""A portable view of the alarm, tests before the first return and visit traffic."""
import json
from pathlib import Path

import numpy as np


def render(out, experiment="F00055"):
    report=json.loads((out/'summary.json').read_text())
    for key,first in report['starts'].items():
        with np.load(out/f'{key}-fork.npz') as src:
            values=src['signals'][:,1]
        width=report.get('width',4)
        history=np.lib.stride_tricks.sliding_window_view(values,128+width)
        recent=history[:,-width:].mean(1)
        reference=history[:,:128]
        level=reference.mean(1)+np.maximum(.1,3*reference.std(1))
        crossing=np.flatnonzero(recent>level)
        assert (int(crossing[0])+128+width if len(crossing) else None)==(
                first['alarm']['step'] if first['alarm'] else None)
        last=first['alarm']['step'] if first['alarm'] else len(values)
        first['graph']=[[j,float(recent[j-128-width]),float(level[j-128-width])]
                        for j in range(max(128+width,last-159),last+1)]
    src=Path(__file__).with_suffix('.html.in').read_text()
    page=src.replace('__DATA__',json.dumps(report,separators=(',',':'))).replace('__EXP__',experiment)
    (out/'comparison.html').write_text(page)

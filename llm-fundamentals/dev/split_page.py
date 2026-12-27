"""Show simultaneous prediction and allocation snapshots in an offline page."""
import json
from pathlib import Path

import numpy as np


def render(out, experiment="F00064"):
    j=json.loads((out/'summary.json').read_text())
    for key,arms in j['arms'].items():
        info=j['starts'][key]
        with np.load(out/f'{key}-fork.npz') as f:
            local=f['local']
            info['before_peak']=float(local[:6144].max())
            info['alarm_rows']=local[6144:].tolist()
        for mode,v in arms.items():
            with np.load(out/f'{key}-{mode}.npz') as f:
                delay=info['delay']
                chosen=f['choice']
                correct=f['best']
                assert len(chosen)==v['end']-delay
                blocks=[]
                for t in range(0,v['end'],64):
                    cut=slice(max(0,t-delay),t+64-delay)
                    best=correct[cut]
                    blocks.append(dict(start=t+1,stop=t+64,rows=len(best),
                         saved=int(chosen[cut].sum()),leads=int(best.sum()),
                         loss=float(f['total'][t:t+64].mean())))
                assert sum(v['saved'] for v in blocks)==int(chosen.sum())
                v['blocks']=blocks
    tmpl=Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(tmpl.replace('__DATA__',json.dumps(j,separators=(',',':')))
                                      .replace('__EXP__',experiment))

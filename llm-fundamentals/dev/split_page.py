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
                    cut=slice(max(0,t-delay),max(0,t+64-delay))
                    best=correct[cut]
                    blocks.append(dict(start=t+1,stop=t+64,rows=len(best),
                         saved=int(chosen[cut].sum()),leads=int(best.sum()),
                         loss=float(f['total'][t:t+64].mean())))
                assert sum(v['saved'] for v in blocks)==int(chosen.sum())
                v['blocks']=blocks
    tmpl=Path(__file__).with_suffix('.html.in').read_text()
    if j['schedule']=='ordered':
        detail=('The detector compares 64 recent excerpts with earlier text. After calibration, '
                'the distance must stay above threshold for 32 consecutive observations. '
                'The two models only begin competing on the following excerpt.')
        signal=(" el('signal').textContent='Seed '+data.seed+'. '+(first.autonomous?"
                "'The longest earlier run above threshold was '+first.alarm.longest+'. "
                "During '+name(key[1])+', excerpt '+first.delay+' confirmed a run of 32. "
                "The distance was '+first.alarm.actual.toFixed(1)+' against a threshold of '"
                "+first.alarm.limit.toFixed(1)+'. Both learners then ran at one tenth the original rate.'"
                ":'The detector did not recruit a second learner.')")
    else:
        detail='After each 128-target excerpt, temporary letter predictors compare their accumulated loss with a slow table. One must save more than 64 bits to trigger the alarm. No model receives the text name or a switch flag.'
        signal=" el('signal').textContent='Seed '+data.seed+'. The largest saving before the change was '+first.before_peak.toFixed(2)+' bits. '+(first.autonomous?'On excerpt '+first.delay+' of '+name(key[1])+' a copy saved '+first.alarm.actual.toFixed(2)+' bits. Both learners then ran at one tenth of the starting rate.':'The detector missed its timing limit.')"
    tmpl=tmpl.replace('__DETAIL__',detail).replace('__SIGNAL__',signal)
    (out/'comparison.html').write_text(tmpl.replace('__DATA__',json.dumps(j,separators=(',',':')))
                                      .replace('__EXP__',experiment))

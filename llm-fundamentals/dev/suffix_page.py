"""F00048. Follow one character from the global counts down to its last suffix."""
import json
from pathlib import Path
import numpy as np

import suffix_tree as st


def explain(model, raw):
    rows = st.samples(raw)
    p = np.full(len(rows),1./27)
    repeated = p.copy()
    levels, values = [], []
    for k in range(9):
        t,d,c = st.read(model.levels[k],st.code(rows,k),rows[:,8])
        parent = p
        p = st.interpolate(parent,t,d,c)
        repeated = st.interpolate(repeated,t,d,c,4)
        levels.append(dict(depth=k, loss=float(-np.log2(p).mean()),
                           seen=int((t>0).sum()), new_answer=int(((t>0)&(c==0)).sum()),
                           repeat=float(-np.log2(repeated).mean()),
                           support1=int((t==1).sum())))
        values.append(np.stack([t,d,c,p,repeated],axis=1))
    values = np.stack(values,axis=1)
    sample = np.random.default_rng(2748).choice(len(rows),100,replace=False)
    cost = np.log2(values[:,4,3]/p)
    sample = np.r_[np.argmax(cost),np.argmin(cost),sample]
    examples = [dict(context=raw[i:i+8].decode(),answer=chr(raw[i+8]),
                     numbers=values[i].tolist(),index=int(i)) for i in sample]
    return dict(levels=levels,examples=examples)


def render(out):
    model = st.Tree()
    with np.load(out/'tree.npz') as r:
        for i in range(9):
            model.levels[i] = {k.split('-')[1]:r[k] for k in r if k.startswith(f'{i}-')}
    _,probes,_ = st.text.corpora()
    report=json.loads((out/'summary.json').read_text())
    report['view']={k:explain(model,probes[k]) for k in 'SG'}
    for k,view in report['view'].items():
        assert view['levels'][-1]['loss']==report['pure']['G'][k]['tree8']
        assert view['levels'][4]['loss']==report['pure']['G'][k]['tree4']
        print(k,[(r['depth'],round(r['loss'],4),r['seen'],r['new_answer']) for r in view['levels']])
    html=Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(html.replace('__DATA__',json.dumps(report,separators=(',',':'))))

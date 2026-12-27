"""F00049. Inspect individual recursive predictions and all whole streams."""
from pathlib import Path
import json
import numpy as np

import suffix_page as old


def render(a):
    result=json.loads((a.out/'summary.json').read_text())
    model=old.st.Tree()
    with np.load(a.tree/'tree.npz') as r:
        for i in range(9):
            model.levels[i]={k.split('-')[1]:r[k] for k in r if k.startswith(f'{i}-')}
    _,probes,_=old.st.text.corpora()
    examples={}
    for k in 'SG':
        data=old.explain(model,probes[k])
        examples[k]=data['examples']
        with np.load(a.out/f'pure-G-{k}.npz') as scores:
            for example in examples[k]:
                p=1/27
                for t,d,c,prev,q in example['numbers']:
                    if t:
                        p=(c+8*d*p)/(t+8*d)
                assert abs(-np.log2(p)-scores['tree8'][example['index']])<1.e-12
    result['examples']=examples
    body=Path(__file__).with_suffix('.html.in').read_text()
    (a.out/'comparison.html').write_text(body.replace('__DATA__',json.dumps(result,separators=(',',':'))))

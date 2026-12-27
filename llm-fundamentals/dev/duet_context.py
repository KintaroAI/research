"""F104 exploratory breakdown of forecast gains by position within a word."""
import json
import sys
from pathlib import Path

import numpy as np


def costs(path):
    with np.load(path) as f:
        x = f['rolling_logits'].astype(float)
        ids = f['rolling_ids']
    z = x - x.max(-1,keepdims=True)
    p = np.exp(z)
    p /= p.sum(-1,keepdims=True)
    return -np.log2(np.take_along_axis(p.mean(-2),ids[...,None],axis=-1)[...,0])


def report(out):
    w = json.loads((out/'writing.json').read_text())
    raw = [a+b for a,b in zip(w['prompts'],w['real'])]
    alpha = np.array([[c.isalpha() for c in s] for s in raw])
    curr,prev = alpha[:,128:],alpha[:,127:-1]
    masks = {'starts':curr&~prev, 'interior':curr&prev,'other':~curr}
    assert np.all(sum(masks.values())==1)
    numbers = {}
    samples = np.random.default_rng(2947).integers(100,size=(4000,100))
    for arm in ('compete','random'):
        d = costs(out/(arm+'-10000-scores.npz'))-costs(out/(arm+'_parent-10000-scores.npz'))
        scores = json.loads((out/'summary.json').read_text())['arms']
        np.testing.assert_allclose(d.mean(),scores[arm]['raw']-scores[arm+'_parent']['raw'],atol=1e-6)
        for k,hit in masks.items():
            count = hit.sum(1)[samples].sum(1)
            means = (d*hit).sum(1)[samples].sum(1)/count
            numbers.setdefault(k,dict(n=int(hit.sum())))[arm] = [
                d[hit].mean(),*np.quantile(means,[.025,.975]).tolist()]
    return numbers


if __name__=='__main__':
    folder = Path(sys.argv[1])
    numbers = report(folder)
    (folder/'context.json').write_text(json.dumps(numbers,indent=2)+'\n')
    print(numbers)

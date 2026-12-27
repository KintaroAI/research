"""F103 exploratory checks. Use only archived labels, forecasts and masked packets."""
import json
from pathlib import Path
import sys

import numpy as np


def cue(lines):
    """Treat each prompt as an opaque identifier. Repeated draws can leave a fingerprint."""
    rows = [line.replace(r'\n','\n').split('|') for line in lines]
    generated = np.array([list(r[3]) for r in rows])
    guesses = []
    for i,(_,a,b,_) in enumerate(rows):
        same = (generated==generated[i]).sum(1)
        same[i] = -1
        votes = [max(same[j] for j,other in enumerate(rows) if p in other[1:3]) for p in (a,b)]
        guesses.append('A' if votes[0]>votes[1] else 'B' if votes[1]>votes[0] else '-')
    return guesses


def audit(out):
    key = json.loads((out/'key.json').read_text())
    hits = {}
    for name,meta in key.items():
        guesses = cue((out/'blind'/f'{name}.txt').read_text().splitlines())
        for (arm,_,_,correct),guess in zip(meta['trials'],guesses,strict=True):
            hits.setdefault(arm,[]).append(.5 if guess=='-' else int(correct==guess))
    words = {}
    for k,arm in json.loads((out/'writing.json').read_text())['arms'].items():
        letter = np.array([[c.isalpha() for c in t] for t in arm['text']])
        inside = letter[:,1:] & letter[:,:-1]
        change = np.diff(arm['routes'])!=0
        words[k] = dict(inside=int(inside.sum()),midword=int((inside&change).sum()),
                        low=int(change.sum(1).min()),high=int(change.sum(1).max()))
    loss = {}
    for k in ['tree.mix','pair.mix','flat.mix','solo48','pair.1','tree.1']:
        with np.load(out/f'{k}-real.npz') as a:
            p = np.take_along_axis(a['probs'],a['ids'][...,None],axis=-1)
            loss[k] = -np.log2(p.astype(float)).mean((1,2))
    rng = np.random.default_rng(2941)
    draw = rng.integers(100,size=(4000,100))
    delta = {}
    for k,y in loss.items():
        d = loss['pair.mix']-y
        delta[k] = [d.mean(),*np.quantile(d[draw].mean(1),[.025,.975]).tolist()]
    return dict(midword=words, opaque_prompt={k:sum(v)/len(v) for k,v in hits.items()},
                pair_mix_minus=delta)


if __name__=='__main__':
    root = Path(sys.argv[1])
    summary = audit(root)
    (root/'audit.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(summary['opaque_prompt'],summary['pair_mix_minus'],summary['midword']['tree.1'])

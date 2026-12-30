"""F418. Secondary read-only check for exact train fragments, after verification."""
from pathlib import Path
import sys
import numpy as np
from subword_recheck import corpus_matches
from subword_common import load, stream

root, out = map(Path,sys.argv[1:])
p = root/'exp_00257/001_corpus'
x = np.load(out/'inputs.npz')
r = x['report'][:, :24]
q = dict(row=r, source=r[:, :16], future=r[:, 16:])
f = np.asarray(load(p/'verified.json')['splits']['train']['frequencies'])
hits = corpus_matches(stream(p, 'train'), q, f)
assert [int(v.sum()) for v in hits.values()] == [11, 199, 2765]
fresh = ~(hits['source'] | hits['future'])
strict = fresh & x['strict']
both = fresh & fresh[x['ending']] & x['eligible']
print('Full hits, source and target hits', [v.sum().item() for v in hits.values()])
print('Unseen, unseen strict and matched fresh pairs', fresh.sum(), strict.sum(), both.sum())
for k in ('Full','Tail','Copy','Shift','Sibling','Split','Pool','Last','Blank'):
    with np.load(out/(k+'.npz')) as a:
        def b(name):
            return ((a[name+'_total']-a[name+'_chosen'])[:, :8]/np.log(2)).mean(1)
        v = b('direct')
        print(k, 'fresh, fresh-strict, same-end swap gain', v[fresh].mean(), v[strict].mean(),
              (b('ending')-v)[both].mean())

"""F677 post-hoc attribution. No candidate or score is changed."""
from pathlib import Path
import json
import sys

import numpy as np

from . import record
from .common import dump


def inspect(out):
    expected = json.loads((out/'results.json').read_text())['10']
    with np.load(out/'size10.npz') as f:
        x, at, truth, winner, wire = (f[k] for k in ('x','at','truth','winner','wire'))
    # Ten-piece clause spans exactly eight positions from first to last name.
    # Thus exactly one window can copy all three positions of either transfer.
    row = np.arange(len(x))[:,None]
    start = truth.min(2).astype(int)
    assert np.array_equal(at[row,start],truth)
    v = record.strength(wire)
    weakest = v[row,start].min(1)
    outliers = {}
    for column,name in ((3,'1'),(4,'edges')):
        chosen = winner[:,column]
        positions = at[row,chosen]
        wrong = ~(positions[:,:,None] == truth[:,None]).all(3).any(2)
        assert (~wrong.any(1)).sum() == expected[name]['both']
        # Assign each copied word to the full first clause, second clause,
        # or neutral text. A wrong record can mix both adjacent clauses.
        inside = ((positions[...,None] >= start[:,None,None]-1) &
                  (positions[...,None] <= start[:,None,None]+8))
        assert (inside.sum(3)<=1).all()
        seen = inside.any(2).sum(2)
        filler = (~inside.any(3)).any(2)
        cats = dict(neutral_only=seen==0, within_one=(seen==1)&~filler,
                    with_background=(seen==1)&filler, mixed_events=seen==2)
        assert (sum(a.astype('i2') for a in cats.values())==1).all()
        scores = v[row,chosen]
        assert (scores[wrong] >= np.broadcast_to(weakest[:,None],scores.shape)[wrong]).all()
        outliers[name] = dict(
            cases_losing_one=int((wrong.sum(1)==1).sum()), cases_losing_two=int(wrong.all(1).sum()),
            wrong_records=int(wrong.sum()),
            repeated_actor_position=int((wrong & (positions[:,:,0]==positions[:,:,2]) &
                (positions[:,:,0,None,None]==truth[:,None,:,::2]).any((2,3))).sum()),
            tied_with_weaker_true=int((wrong & (scores==weakest[:,None])).sum()),
            **{key:int((wrong & mask).sum()) for key,mask in cats.items()})
    print('F677 ten-piece competition',outliers)
    dump(out/'competition.json',outliers)


if __name__ == '__main__':
    inspect(Path(sys.argv[1]))

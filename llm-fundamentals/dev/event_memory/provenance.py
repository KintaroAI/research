"""F674. Recount actual word origins versus coincidental identities after each cut."""
import json
from pathlib import Path
import sys

import numpy as np


def verify(folder):
    stats = json.loads((folder/'boundaries.json').read_text())
    with np.load(folder/'confirm64.npz') as cases:
        use = cases['pos']==3
        x,y,t = [cases[s][use] for s in ('x','y','template')]
    at = 24+np.array([(1,4,6),(6,4,1)]*3+[(1,5,3),(6,4,0)])[t]
    gold = np.take_along_axis(x,at,1)
    counts = {}
    def decode(w):
        return [np.ascontiguousarray(w[...,i:i+2]).view(d)[...,0]
                for i,d in [(0,'<u2'),(2,'<f2')]]
    with np.load(folder/'boundaries.npz') as z:
        for shift in range(8):
            name = f'cut{shift}'
            ix = z[name+'_at'].astype(int)
            tokens,_ = decode(z[name+'_wire'])
            seq = np.roll(x,-shift,axis=1)
            assert np.array_equal(tokens,np.take_along_axis(seq,ix,axis=1))
            assert (ix//8==ix[:,:1]//8).all()
            correct = (tokens==gold).all(1)
            assert correct.sum()==stats[name]['first']
            can_copy = ((seq.reshape(len(x),8,8,1)==gold[:,None,None,:]).any(2)).all(2).any(1)
            truth = at-shift
            same = (truth//8==truth[:,:1]//8).all(1)
            sourced = (ix==truth).all(1)
            assert (correct<=can_copy).all() and (sourced<=correct).all()
            counts[name] = dict(correct=int(correct.sum()),literal_impossible=int((~can_copy).sum()),
                                split=int((~same).sum()),source=int(sourced.sum()),
                                accidental=int((correct&~sourced).sum()))
        with np.load(folder/'fresh/answers64.npz') as fresh:
            a = fresh['wire'][use]
            b = z['cut0_wire']
            assert np.array_equal(fresh['selected'][use],z['cut0_at'])
            assert np.array_equal(decode(a)[0],decode(b)[0])
            delta = abs(decode(a)[1].astype('f4')-decode(b)[1].astype('f4'))
            counts['batch'] = dict(changed=int((delta>0).any(1).sum()),max=float(delta.max()))
        for key in ('dual','dual_swap'):
            two = z[key+'_top_two']
            labels,values = decode(two)
            sums = values.astype('f4').sum(-1)
            assert (sums[:,0]>=sums[:,1]).all()
            tied = sums[:,0]==sums[:,1]
            changed = (z['dual_answer']!=z['dual_swap_answer']).any(1)
            assert np.array_equal(changed,tied)
            counts[key] = dict(ties=int(tied.sum()))
    (folder/'provenance.json').write_text(json.dumps(counts,indent=2)+'\n')
    print('Checked cut origins, repeated-score differences, and swap ties',counts)


if __name__=='__main__':
    verify(Path(sys.argv[1]))

"""F204 independent audit from F158 words, per-head signals, addresses and logits."""
from pathlib import Path
import hashlib
import json
import math
import sys

import numpy as np

read = lambda file: json.loads(file.read_text())
sha = lambda file: hashlib.sha256(file.read_bytes()).hexdigest()


def reconstruct(signals,cuts,rows):
    """Read saved probabilities, never the selector's output. Recompute all spans."""
    rng = np.random.default_rng(204)
    choices = []
    for signal,cut,r in zip(signals,cuts,rows,strict=True):
        early = signal[:,:,0].astype(np.longdouble)
        last = signal[:,:,1].astype(np.longdouble)
        # Sum each head independently, using wider precision than the live selector.
        rise = np.clip(last-early,0,None)
        values = dict(Rise=rise,Third=rise[:,:,:4],Mass=last,Past=early)
        lookup = dict(Raw=0,Ordered=0)
        for b in (4,64):
            starts = list(range(0,cut-b+1,1 if b==4 else b))
            lookup['Early'+str(b)] = 0
            lookup['Last'+str(b)] = starts[-1]
            lookup['Random'+str(b)] = int(rng.choice(starts))
            lookup['Oracle'+str(b)] = r['first'] if b==4 else r['first']-r['first']%64
            for name,attention in values.items():
                options = np.stack([attention[:,:,:,s:s+b].sum((2,3)) for s in starts])
                lookup[name+str(b)] = np.asarray(starts)[np.argmax(options,axis=0)]
        choices.append(lookup)
    return {k:np.stack([np.broadcast_to(v[k],(2,2)) for v in choices]) for k in choices[0]}


def logits_to_scores(z,rows):
    probs = np.empty((len(rows),2,2,2))
    for i,row in enumerate(rows):
        for c,word in enumerate(row['pair']):
            part = z[i,:,:,c,:len(word),:]
            part = part-part.max(-1,keepdims=True)
            lp = (part-np.log(np.exp(part).sum(-1,keepdims=True)))/math.log(2)
            probs[i,:,:,c] = sum(lp[:,:,j,a] for j,a in enumerate(word.encode()))
    return probs


def check_effect(probs,record):
    old,recent = np.empty(len(probs)),np.empty(len(probs))
    held = np.zeros(len(probs),bool)
    matched = swapped = strict_recent = 0
    for i,story in enumerate(probs):
        aa = story[0,0,0]-story[0,0,1]
        bb = story[1,1,1]-story[1,1,0]
        ab = story[0,1,0]-story[0,1,1]
        ba = story[1,0,1]-story[1,0,0]
        correct = min(aa,bb)>0
        matched += correct
        swapped += min(ab,ba)>0
        held[i] = min(aa,bb,ab,ba)>0
        strict_recent += correct and max(ab,ba)<0
        old[i] = ((aa+ba)+(ab+bb))/4
        recent[i] = (aa+bb)/2-old[i]
    assert (record['matched'],record['swapped'],record['strict'],record['recent_strict'])==(
        matched,swapped,held.sum(),strict_recent)
    for k,v in [('memory',old),('recent',recent)]:
        np.testing.assert_allclose([v.mean(),np.median(v)],[record[k]['mean'],record[k]['median']],
                                   rtol=0,atol=1e-7)
        assert (v>0).sum()==record[k]['positive']
    return held


def inspect(out,source):
    setup = read(out/'setup.json')
    info = read(out/'verified.json')
    assert info==read(out/'scores.json') and info['setup']==sha(out/'setup.json')
    rows = read(source/'setup.json')['rows'][256:384]
    assert len(rows)==len(info['rows'])==128
    cuts = [64*((r['target']-128)//64) for r in rows]
    for r,s,c in zip(rows,info['rows'],cuts,strict=True):
        assert all(r[k]==s[k] for k in r) and s['cut']==c and r['first']+4<=c
    assert info['signals']==sha(out/'signals.npz')
    with np.load(out/'signals.npz') as data:
        p = data['attention']
        assert p.shape==(2,2,2,8,sum(cuts)) and p.min()>=0 and p.max()<=1
        chunks = np.split(p,np.cumsum(cuts)[:-1],axis=-1)
        assert all(v.sum(-1).max()<=1+1e-7 for v in chunks)
        expected = reconstruct(chunks,cuts,rows)
    assert set(expected)==set(info['results']) and len(expected)==18
    print('arm, matched, swapped, strict old/recent, median old bits, covered (all four/any/cells), '
          'strict despite miss, mean stored/read bytes')
    held = {}
    for k,record in info['results'].items():
        path = out/(k+'.npz')
        assert sha(path)==record['rows']
        with np.load(path) as data:
            pos = data['addresses']
            assert pos.dtype==np.dtype('<u2')
            np.testing.assert_array_equal(expected[k],pos)
            probs = logits_to_scores(data['logits'].astype(float),rows)
            np.testing.assert_allclose(probs,data['scores'],rtol=0,atol=1e-7)
        held[k] = check_effect(probs,record)
        if k in setup['strict']:
            assert held[k].sum()==setup['strict'][k]
        b = 0 if k in ('Raw','Ordered') else (64 if k.endswith('64') else 4)
        coverage = record['coverage']
        if b:
            ok = np.empty((128,2,2),bool)
            for i,r in enumerate(rows):
                name = set(range(r['first'],r['first']+len(r['pair'][0].encode())))
                for m,l in np.ndindex(2,2):
                    start = int(pos[i,m,l])
                    assert start+b<=cuts[i] and (b==4 or start%64==0)
                    ok[i,m,l] = name.issubset(range(start,start+b))
            all_four = ok.reshape(-1,4).all(-1)
            assert coverage['total']==int(ok.sum()) and coverage['crossings']==ok.sum(0).tolist()
            assert coverage['all_four']==all_four.sum() and coverage['any_four']==ok.any((1,2)).sum()
            assert coverage['strict_despite_miss']==(held[k]&~all_four).sum()
            assert coverage['changes_with_recent']==(pos[:,:,0]!=pos[:,:,1]).sum()
            assert coverage['distinct']==np.unique(pos).size
        else:
            assert coverage is None
        store,used = [],[]
        for c in cuts:
            roots = 0 if k=='Raw' else c//64
            store.append(1024*(roots+(0 if k=='Ordered' else c)))
            used.append(1024*(roots+(c if k=='Raw' else b))+2*bool(b))
        cost = record['cost']
        assert cost['storage_bytes']==np.mean(store) and cost['read_bytes']==np.mean(used)
        assert cost['expanded']==(0 if k=='Raw' else np.mean(cuts))
        heads = 8 if k.startswith(('Rise','Mass','Past')) else (4 if k.startswith('Third') else 0)
        times = np.array([r['target'] for r in rows])
        assert cost['provisional_pairs']==np.mean(times*(times+1)*2)*(heads==8)
        assert cost['query_causal_pairs']==np.mean(17*times-136)*heads
        assert cost['cpu_signal_bytes']==np.mean(cuts)*heads*16
        values = '-' if not coverage else [coverage[x] for x in
                                           ('all_four','any_four','total','strict_despite_miss')]
        print(k,record['matched'],record['swapped'],int(held[k].sum()),record['recent_strict'],
              round(record['memory']['median'],5),values,cost['storage_bytes'],cost['read_bytes'])
    assert len(info['contrasts'])==24
    draws = np.random.default_rng(204).integers(0,128,(5000,128))
    for pair,contrast in info['contrasts'].items():
        a,b = pair.split('-')
        delta = held[a].astype(int)-held[b]
        ci = np.quantile(delta[draws].mean(1),[.025,.975])
        np.testing.assert_allclose([delta.mean(),*ci],[contrast['gain'],*contrast['ci']],rtol=0,atol=1e-7)
        if a.startswith('Rise'):
            print(pair,round(delta.mean(),6),np.round(ci,6))
    count = held['Rise4'].sum()*5>=held['Oracle4'].sum()*4
    shift = info['results']['Rise4']['memory']['median']>=.8*info['results']['Oracle4']['memory']['median']
    gain = all(info['contrasts']['Rise4-'+k+'4']['ci'][0]>0 for k in ('Early','Last','Random','Past'))
    assert info['checks']==dict(count=count,influence=shift,gain=gain)
    assert info['decision']==('negative' if not count or not shift else ('success' if gain else 'inconclusive'))
    assert not info['protocol']['routine_nlogn']
    print('audit passed',info['decision'],info['checks'],info['protocol'])


if __name__=='__main__':
    inspect(*map(Path,sys.argv[1:]))

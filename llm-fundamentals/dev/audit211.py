"""Independent F211 scoring, slot audit and profile selection. NumPy only."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


POLICIES = ('Early','All','Static','Tuned')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def close(a,b,tol=1e-10):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)


def fitted(source,seed):
    record = load(source/'verified.json')
    profile = record['profiles']
    path = source/f'{seed}.npz'
    assert digest(path)==record['records'][str(seed)]['sha']
    with np.load(path) as raw:
        fit = raw['validation'].sum((1,2))
    return dict(Static=[profile[i] for i in fit[:,:9].argmin(1)],
                Tuned=[profile[i] for i in fit.argmin(1)])


def profile(name,w,s):
    c = len(w)
    parts = np.full(c,8)
    if name=='Time8' or c<16:
        return parts
    d = np.log2(w/32)
    k = np.floor(s.astype(float)*4)
    rules = dict(Long=d,Short=-d,Key=k,Blend=k+d,Mass=k+3*d)
    ranking = next(q for key,q in rules.items() if name.startswith(key))
    ids = np.argsort(-ranking,kind='stable')
    if name.endswith('Sharp'):
        n,high,low = c//5,32,2
    elif name.endswith('Wide'):
        n,high,low = c//7,32,4
    else:
        n,high,low = c//(8 if name.endswith('Mild') else 4),16,4
    parts[ids[:n]] = high
    need = int(parts.sum()-8*c)
    parts[ids[-need//(8-low):]] = low
    assert parts.sum()==8*c
    return parts


def structure(t):
    """Count completed intervals by walking every boundary independently."""
    depth = t.bit_length()-1
    probes = [1,3,7]+[9]*(depth-7)
    lengths = np.concatenate([np.full(n-4,t>>i) for i,n in enumerate(probes) if i>=2])
    valid,visits,local,old = [],0,0,0
    for start in range(0,t,32):
        cut = max(0,start//128*128-128)
        local += sum(i+1-cut for i in range(start,start+32))
        old += min(128,cut)*32
        active = []
        for i,n in enumerate(probes):
            current = cut//(t>>i)
            entries = min(current,8+current%2)
            visits += entries
            if i>=2:
                active.extend(j+4<entries for j in range(n-4))
        valid.append(active)
    eligible = 32*sum(sum(row)>=16 for row in valid)
    return probes,lengths,np.array(valid,bool),visits,local+old,eligible


def audit_trace(path,record,arm,seed,fits,t=8192):
    base = arm.removeprefix('Random')
    probes,width,eligible,visits,exact,opportunities = structure(t)
    labels = {**fits,'Uniform':['Time8']*16,'Early':['ShortSharp']*8+['Time8']*8,
              'All':['ShortSharp']*16}
    if base=='Time8':
        assert record['trace'] is None
        return
    assert digest(path)==record['trace']
    with np.load(path) as trace:
        plan,x,scores,winners = [trace[k] for k in ('parts','starts','scores','winners')]
    assert np.isfinite(scores).all() and np.all((x>=0)==eligible)
    assert np.all(plan.sum(-1)==8*len(width))
    assert (plan[:,:,~eligible]==8).all()
    for tile,valid in enumerate(eligible):
        cut = max(0,tile//4-1)*128
        w = width[valid]
        for l,h in np.ndindex(4,4):
            addr = x[l,h,tile,valid]
            old_leaves = winners[l,h,tile]
            leaves = old_leaves[old_leaves>=0].astype(int)*32
            assert len(leaves)==min(4,cut//32)
            assert np.all(addr%w==0)
            assert np.all(np.diff(addr)[np.diff(w)==0]>0)
            starts = np.concatenate([leaves,addr])
            sizes = np.concatenate([np.full(len(leaves),32),w])
            order = starts.argsort()
            assert np.array_equal(starts[order],sizes[order].cumsum()-sizes[order])
            assert int(sizes.sum())==cut
            name = labels[base][4*l+h]
            p = profile(name,w,scores[l,h,tile,valid])
            if arm.startswith('Random'):
                p = np.random.default_rng([211,seed,l,h,tile]).permutation(p)
            assert np.array_equal(p,plan[l,h,tile,valid])
    cost = record['work']
    assert cost['first_nonuniform_tiles']==(plan!=8).any(-1).sum()
    assert cost['first_singleton_groups']==((plan==width)&eligible).sum()
    layers = sum(any(p.startswith(('Mass','Key','Blend')) for p in labels[base][i:i+4]) for i in range(0,16,4))
    nbins = int(65+3*np.log2(width.max()/32))
    assert cost['scalar_allowance']['buckets']==8*4*layers*(t//32)*nbins


def cost_check(work,arm,t=8192):
    if arm=='Full':
        assert work['causal_pairs']==16*(t*(t+1)//2) and work['rectangle_pairs']==16*t*t
        return
    probes,width,valid,visits,exact,eligible = structure(t)
    tile_count = (t//32)*16
    packed = len(width)*tile_count
    assert work['tiles']==tile_count and work['parents']==16*valid.sum()
    assert work['padded_parents']==packed and work['eligible_bytes']==eligible
    assert work['probe_dots']==16*visits and work['padded_probe_dots']==tile_count*sum(probes)
    assert work['slots']==384+8*len(width)
    assert work['rectangle_pairs']==16*t*work['slots']
    assert work['causal_pairs']==16*(exact+32*8*valid.sum())
    assert work['padded_vector_ops']==2*work['rectangle_pairs']+work['padded_probe_dots']
    assert work['mean_vector_ops']==32*((t//4)*4+2*(t//4-1)+t*(arm!='Time8'))
    cells = t+(t-1 if arm!='Time8' else sum(t//(n//8) for n in set(width)))
    assert work['gather_table_bytes_per_layer']==cells*4*2*64*4
    assert work['summaries']==16*32*8*valid.sum()
    charge = work['scalar_allowance']
    assert charge['beam']==tile_count*sum(2*p*p for p in probes)
    assert charge['packing']==packed*8*(3 if arm=='Time8' else 12)
    assert charge['allocation']==packed*64*(arm!='Time8')
    assert charge['permutation']==packed*arm.startswith('Random')
    if arm=='Time8':
        assert charge['buckets']==0


def audit_contrasts(rows,result):
    draws = np.random.default_rng(211).integers(0,32,(10000,32))
    expected = {}
    def better(candidate,control):
        item = result['comparisons'][candidate][control]
        return item['gain']>=.005 and item['ci'][0]>0
    for candidate,ref in result['comparisons'].items():
        for baseline,info in ref.items():
            gap = rows[baseline]-rows[candidate]
            lo,hi = np.percentile(gap[draws].mean(axis=1),[2.5,97.5])
            close([info['gain'],*info['ci']],[gap.mean(),lo,hi])
            assert int((gap>0).sum())==info['wins']
        expected[candidate] = bool(ref['Full']['gain']>=-.05 and better(candidate,'Time8')
                                   and better(candidate,'Random'+candidate))
        print(candidate,'base and shuffled',ref['Time8'],ref['Random'+candidate])
    assert set(expected)==set(POLICIES) and expected==result['tests']
    assert expected['Early']==result['passed'] and better('Tuned','Static')==result['extra']


def main(out,prior,source):
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    gate = load(out/'setup.json')
    assert gate['prior']==digest(prior/'verified.json') and gate['replay']==digest(source/'verified.json')
    for seed in (1461,1462):
        key = str(seed)
        fits = fitted(source,seed)
        assert gate['profiles'][key]==fits
        trial = result['seeds'][key]
        rows = {}
        old = load(prior/'verified.json')['seeds'][key]['arms']
        for ref in ('Time16','Key'):
            archive = prior/f'{seed}-{ref}.npy'
            assert digest(archive)==old[ref]['sha']
            rows['F189-'+ref] = np.load(archive)[:,:,0].astype(float).mean(1)
        print(seed,'bits per byte, error %, last-quarter bits, run and plan s, MiB, first singleton groups')
        assert len(trial['arms'])==11
        for arm,r in trial['arms'].items():
            path = out/f'{seed}-{arm}.npy'
            assert r['sha']==digest(path)
            data = np.load(path).astype(float)
            assert data.shape==(32,8192,2) and np.isfinite(data).all()
            assert (data[:,:,0]>=0).all() and np.isin(data[:,:,1],[0,1]).all()
            rows[arm] = data[:,:,0].mean(1)
            close([r['bpb'],r['error']],data.mean((0,1)))
            close(r['rows'],data.mean(1))
            close(r['quarters'],np.stack([x.mean((0,1)) for x in np.split(data,4,axis=1)]))
            if arm in ('Full','Time8'):
                close(r['bpb'],old[arm]['bpb'],1e-4)
            if arm not in ('Full','Time8'):
                end = 8192 if arm=='Uniform' else 2048
                close(data[:,:end],np.load(out/f'{seed}-Time8.npy')[:,:end],1e-4)
            cost_check(r['work'],arm)
            if arm!='Full':
                audit_trace(out/f'{seed}-{arm}-first.npz',r,arm,seed,fits)
            print(arm,round(r['bpb'],6),round(100*r['error'],4),round(r['quarters'][-1][0],6),
                  round(r['seconds'],3),round(r['prepare_seconds'],3),round(r['peak_MiB'],1),
                  r['work'].get('first_singleton_groups'))
        audit_contrasts(rows,trial)
        print(seed,trial['tests'],'extra',trial['extra'])
    passed = sum(r['passed'] for r in result['seeds'].values())
    assert result['decision']==['negative','inconclusive','success'][passed]
    assert result['extra']==all(r['extra'] for r in result['seeds'].values())
    print('audit passed',result['decision'],result['extra'])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

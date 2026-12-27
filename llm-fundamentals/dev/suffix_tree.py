"""F00048. Pooled suffix predictions with a shorter parent for every branch."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import matched_text as text
from small_networks import samples

N = 27
METHODS = ('flat4','flat8','tree4','tree8','repeat','counts')


def lookup(keys, values, query):
    """Zero for an unseen integer key, including keys outside the stored range."""
    index = np.minimum(np.searchsorted(keys, query), len(keys)-1)
    return np.where(keys[index]==query, values[index], 0)


def code(rows, length):
    assert rows.ndim==2 and rows.shape[1]==9 and 0<=length<=8
    return rows[:,8-length:8] @ (N**np.arange(length-1,-1,-1,dtype=np.int64))


def level(rows, length, old=None):
    """Count local successors, then merge the previous counts by addition."""
    successors, freq = np.unique(code(rows,length)*N + rows[:,8],return_counts=True)
    if old is not None:
        combined = np.union1d(successors,old['keys'])
        freq = (lookup(successors,freq,combined) + lookup(old['keys'],old['freq'],combined))
        successors = combined
    contexts, starts, distinct = np.unique(successors//N,return_index=True,return_counts=True)
    total = np.add.reduceat(freq,starts)
    assert (distinct<=N).all() and (freq>0).all() and total.max() < 2**32
    assert total.sum()==len(rows)+(0 if old is None else old['total'].sum())
    return dict(contexts=contexts,total=total.astype(np.uint32),distinct=distinct.astype(np.uint8),
                keys=successors,freq=freq.astype(np.uint32))


def read(table, ids, target):
    t,d = (lookup(table['contexts'],table[k],ids).astype(np.float64) for k in ('total','distinct'))
    c = lookup(table['keys'],table['freq'],N*ids+target).astype(np.float64)
    return t,d,c


def interpolate(p,t,d,c,m=1):
    return np.divide(m*c+d*p,m*t+d,out=p.copy(),where=t>0)


class Tree:
    def __init__(self):
        self.levels = {}

    def train(self, rows):
        assert rows.dtype==np.int64 and (rows>=0).all() and (rows<N).all()
        for i in range(9):
            self.levels[i] = level(rows,i,self.levels.get(i))

    def describe(self):
        return [dict(depth=i,contexts=len(x['contexts']),successors=len(x['freq']),
                     samples=int(x['total'].sum()),size=sum(a.nbytes for a in x.values()))
                for i,x in self.levels.items()]

    def records(self):
        return {f'{i}-{k}':v for i,x in self.levels.items() for k,v in x.items()}

    def score(self, rows):
        p = np.full(len(rows),1./N)
        repeated = p.copy()
        result = {}
        for length in range(9):
            t,d,c = read(self.levels[length],code(rows,length),rows[:,8])
            p = interpolate(p,t,d,c)
            repeated = interpolate(repeated,t,d,c,4)
            if length in (4,8):
                result['tree'+str(length)] = -np.log2(p)
                result['flat'+str(length)] = np.log2((t+2.7)/(c+.1))
            if length==4:
                result['counts'] = np.log2((4*t+2.7)/(4*c+.1))
        result['repeat'] = -np.log2(repeated)
        assert set(result)==set(METHODS)
        assert all(np.isfinite(v).all() and (v>=0).all() for v in result.values())
        return result


def write(out, name, arrays, verify):
    path = out/(name+'.npz')
    if verify:
        with np.load(path,allow_pickle=False) as r:
            assert set(arrays)==set(r.files)
            for k,v in arrays.items():
                np.testing.assert_array_equal(r[k],v)
    else:
        np.savez(path,**arrays)


def means(result):
    return {k:float(v.mean()) for k,v in result.items()}


def check_early(scores, baseline):
    pair = [scores[k]['tree8'] for k in 'SG']
    return max(pair)>=np.log2(N) or sum(pair)/2>=baseline+.1


def decide(cases):
    first = [r for k,r in cases.items() if k.startswith('512-') and k.endswith('ordered')]
    assert len(first)==2 and len(cases)==12
    return dict(passed=all(r['gain']>=.02 for r in first) and min(r['gain'] for r in cases.values())>=-.02,
                longest_wins=all(r['tree8']<min(r['flat8'],r['tree4']) for r in cases.values()),
                worst_gain=min(r['gain'] for r in cases.values()))


def mixed(a,tree,report,verify):
    cases = report['cases']
    prior = json.loads((a.prior/'summary.json').read_text())
    ordered = json.loads((a.ordered/'summary.json').read_text())
    assert ordered['previous']==text.digest((a.prior/'summary.json').read_bytes())
    for scale,starts in ordered['cases'].items():
        for first,versions in starts.items():
            name = f'{scale}-{first}'
            for version,ref in versions.items():
                tag = name+'-'+version
                path = a.prior/(name+'.npz') if version=='both' else a.ordered/(tag+'.npz')
                with np.load(path,allow_pickle=False) as data:
                    raw = data['raw'].tobytes()
                    result = tree.score(samples(raw))
                    np.testing.assert_array_equal(result['counts'],data['Counts'])
                    scores = means(result)
                    for arm in ('Pair','Hybrid','Counts'):
                        assert float(data[arm].mean())==ref['all']['loss'][arm]
                    if version=='both':
                        assert text.digest(raw)==prior['cases'][name]['stream_sha256']
                    cut = ~data['intact']
                    scores.update(pair=float(data['Pair'].mean()),hybrid=float(data['Hybrid'].mean()),
                                  across=float(result['tree8'][cut].mean()),intact=float(result['tree8'][~cut].mean()))
                scores['gain'] = min(scores['pair'],scores['hybrid'])-scores['tree8']
                cases[tag] = scores
                write(a.out,tag,result,verify)
                print(tag,scores['tree8'],scores['gain'],flush=True)
    report['decision'] = decide(cases)


def archive(folder, prefix):
    expected = {k:h for h,k in (line.split('  ',1) for line in
                               (folder/'SHA256SUMS').read_text().splitlines())}
    for name,h in expected.items():
        if name=='summary.json' or (prefix and name.endswith('.npz')):
            with (folder/name).open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==h
    return expected['summary.json']


def run(a):
    verify = a.action=='verify'
    if not verify:
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty output folder')
        a.out.mkdir(parents=True,exist_ok=True)
    inputs = {k:archive(getattr(a,k),k!='base') for k in ('base','prior','ordered')}
    ref = json.loads((a.base/'summary.json').read_text())
    assert inputs['base']=='4e9eaf09fd086c275073ef376e167eeaa3a1a88cc39944788fbf63b49c75ab01'
    train,probes,meta = text.corpora()
    assert meta==ref['data']
    tree = Tree()
    report = dict(script=text.digest(Path(__file__).read_bytes()),inputs=inputs,pure={},cases={},sizes={})
    for phase in 'SG':
        tree.train(samples(train[phase]))
        report['sizes'][phase]=tree.describe()
        pure = {}
        for k in 'SG':
            scores = tree.score(samples(probes[k]))
            pure[k] = means(scores)
            assert pure[k]['counts']==ref['counts']['checks'][phase+'4'][k]
            if phase=='S':
                assert pure[k]['flat4']==ref['counts']['checks']['S1'][k]
            write(a.out,'pure-'+phase+'-'+k,scores,verify)
        report['pure'][phase]=pure
        print(phase, pure, flush=True)
    write(a.out,'tree',tree.records(),verify)
    from check_suffix_tree import audit
    report['audit']=audit(train,probes,tree.score)
    base = min(sum(r['checks']['G4'].values())/2 for r in (ref['counts'],ref['arms']['20000']))
    report['baseline']=base
    report['stopped']=bool(check_early(pure,base))
    if not report['stopped']:
        mixed(a,tree,report,verify)
    else:
        report['decision']=dict(passed=False)
    print(report['decision'],flush=True)
    path = a.out/'summary.json'
    if verify:
        assert report==json.loads(path.read_text())
    else:
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for key in ('base','prior','ordered','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    args = cli.parse_args()
    if args.action=='page':
        from suffix_page import render
        render(args.out)
    else:
        run(args)

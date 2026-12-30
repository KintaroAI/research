"""F390. Recover each set of paths from the stored directed edges, CPU only."""
from itertools import permutations
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit359 import verify_interval


def solve(a):
    # Use base-eight indexes into dense lookup spaces. Batch on the last axis.
    paths=np.array(list(permutations(range(8))),dtype='i4')
    def idx(x,n):
        return sum(x[:,i:x.shape[1]-n+i+1]*8**(n-i-1) for i in range(n))
    mapping={n:idx(np.array(list(permutations(range(8),n))),n).ravel() for n in [2,4]}
    pc,qc=idx(paths,2).T,idx(paths,4).T
    output=[]
    for i in range(0,len(a['rank']),24):
        ix=np.arange(i,min(i+24,len(a['rank'])))
        def lookup(key,n,rows):
            x=np.zeros((8**n,len(rows)),dtype='i4')
            x[mapping[n]]=a[key][rows].T
            return x
        low=lookup('low',2,ix)
        true=lookup('high',4,ix)
        def maximum(score):
            return np.column_stack((paths[score.argmax(0)],(score==score.max(0)).sum(0)>1))
        def sum_at(values,steps):return sum(values[j] for j in steps)
        def replace(parents,replace_at):
            s=0
            for j in range(7):
                if j in replace_at:s+=low[pc[j]]+parents[qc[j-1]]
                else:s+=2*low[pc[j]]
            return maximum(s)
        output.append(np.stack([
            maximum(sum_at(lookup('child',2,ix),pc)),
            maximum(sum_at(low,pc)),
            maximum(sum_at(true,qc)),
            replace(true,range(1,6)),
            replace(true,[1,3,5]),
            replace(lookup('high',4,ix-1),range(1,6))
        ],axis=1))
    return np.concatenate(output)


def audit(a,r):
    paths=solve(a)
    np.testing.assert_array_equal(a['choices'],paths)
    hits={}
    names=['Child','Low','High','Together','Aligned','Displaced']
    assert len(a['rank'])==r['n']==3840
    for name,choices in zip(names,paths.transpose(1,0,2),strict=True):
        seq=a['rank'][np.arange(3840)[:,None],choices[:,:8]].astype(int)
        hits[name]=(seq==np.arange(8)).all(1)
        v=r['methods'][name]
        assert v['ties']==choices[:,8].sum() and v['exact']==hits[name].sum()
        assert v['links']==sum((seq[:,i]+1==seq[:,i+1]).sum() for i in range(7))
        assert v['precedence']==sum((seq[:,i]<seq[:,j]).sum() for j in range(8) for i in range(j))
    for k,v in r['methods'].items():
        assert (hits[k]&~hits['Low']).sum()==v['rescues']
        assert (~hits[k]&hits['Low']).sum()==v['losses']
    for k in ['Low','Displaced','Child']:
        verify_interval(hits['Together'].astype(float)-hits[k],r['differences'][k])
    x=r['differences']
    point=(hits['Together'].sum()>=192 and
           hits['Together'].sum()-hits['Low'].sum()>=77 and
           hits['Together'].sum()>hits['Displaced'].sum() and
           hits['Together'].sum()-hits['Child'].sum()>=-115)
    bound=all(x[k]['ci95'][0]>c for k,c in [('Low',0),('Displaced',0),('Child',-.03)])
    assert r['decision']==('negative' if not point else 'success' if bound else 'inconclusive')


def main(out,root):
    r,cfg=load(out/'scores.json'),load(out/'setup.json')
    assert r==load(out/'verified.json') and r['setup']==digest(out/'setup.json')
    for k,h in cfg['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==h
    d=root/'exp_00386/001_confirm'
    f=root/'exp_00373/001_scales'
    assert digest(f/'verified.json')==cfg['f373'] and digest(d/'verified.json')==cfg['f386']
    assert digest(d/'panel.npz')==load(d/'source.json')['panel']
    text=np.load(d/'panel.npz')['active'][256:]
    rng=np.random.default_rng(3901)
    perm=rng.permuted(np.tile(np.arange(8,dtype='u1'),(4096,1)),axis=1)[256:]
    for name,step,start in [('Touch',16,80),('Gap',32,24)]:
        v=r['panels'][name]
        path=out/(name+'.npz')
        assert digest(path)==r['raw'][name]
        a=dict(np.load(path))
        np.testing.assert_array_equal(a['rank'],perm)
        ids=np.take_along_axis(a['ids'],perm.argsort(1)[:,:,None],axis=1)
        for j in range(8):
            t=start+step*j
            np.testing.assert_array_equal(ids[:,j],text[:,t:t+16])
        for k in ['Child','Both']:
            intact=(a['read'+k]==a['ids']).all(2)
            assert int(intact.sum())==v['intact'][k]
        audit(a,v)
        print('Checked',name,v['decision'],flush=True)
    assert r['decision']==r['panels']['Touch']['decision']


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))

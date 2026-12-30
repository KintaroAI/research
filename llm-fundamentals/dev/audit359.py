"""F359. Rebuild shuffled rows, enumerate orderings and check every summary on CPU."""
from itertools import permutations
from pathlib import Path
import numpy as np
import sys
from audit257 import load,digest


def solve(m,rank):
    # Enumerate in presentation order. Sorted addition preserves ties under reversal.
    paths=list(permutations(range(4)))
    z=np.stack([np.sort(np.column_stack([m[:,a,b] for a,b in zip(path,path[1:])]),axis=1).sum(1)
                for path in paths],1)
    top=z.argmax(1)
    path=np.asarray(paths)[top]
    true=rank[np.arange(len(rank))[:,None],path].astype('i8')
    exact=(true==np.arange(4)).all(1)
    correct=np.stack([true[:,j]+1==true[:,j+1] for j in range(3)],1)
    ahead=np.stack([true[:,j]<true[:,i] for i in range(4) for j in range(i)],1)
    rates=dict(exact=exact.mean(),either=(exact|(true==np.arange(4)[::-1]).all(1)).mean(),
               first=(true[:,0]==0).mean(),last=(true[:,3]==3).mean(),
               edges=correct.mean(),precedence=ahead.mean(),tied=((z==z.max(1)[:,None]).sum(1)>1).mean())
    return rates,exact


def verify_interval(data,ref):
    rng=np.random.default_rng(3592)
    samples=np.concatenate([data[rng.integers(len(data),size=(50,len(data)),dtype=np.int32)].mean(1)
                              for i in range(100)])
    np.testing.assert_allclose(np.percentile(samples,[2.5,97.5]),ref['ci95'],atol=1e-12,rtol=0)
    assert abs(data.mean()-ref['mean'])<1e-12


def main(out,root):
    cfg=load(out/'setup.json')
    score=load(out/'scores.json')
    assert score==load(out/'verified.json') and score['setup']==digest(out/'setup.json')
    for k,h in cfg['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==h
    for k,h in score['raw'].items():assert digest(out/(k+'.npz'))==h
    a=np.load(root/'exp_00348/001_gap/panel.npz')
    x=a['windows'][a['arrival'][128:].flatten()]
    pieces=[bytes.fromhex(s) for s in load(root/'exp_00257/001_corpus/pieces.json')]
    extra=[]
    for i,t in enumerate(x):
        seq=[pieces[j] for j in t]
        br=[j for j in range(1,len(seq)) if seq[j-1][-1:] in (b'.',b'!',b'?')
            and seq[j][:1]==b' ' and b'A'<=seq[j][1:2]<=b'Z']
        valid=[l for l,r in zip(br,br[1:]) if r>=l+16]
        if len(valid)>=4:extra.append((i,valid[:4]))
    assert ('Sentence' in score['results'])==(len(extra)>=256)
    for name,results in score['results'].items():
        q=np.load(out/(name+'.npz'))
        perm=q['perm']
        if name=='Sentence':
            ix,pos=zip(*extra)
        else:
            ix=np.arange(8192)
            pos=np.tile(32+np.arange(4)*(16 if name=='Contiguous' else 32),(8192,1))
        np.testing.assert_array_equal(ix,q['rows'])
        np.testing.assert_array_equal(pos,q['pos'])
        np.testing.assert_array_equal(np.sort(perm,axis=1),np.tile(np.arange(4),(len(ix),1)))
        text=np.stack([[x[j,b:b+16] for b in starts] for j,starts in zip(ix,pos)])
        expected=text[np.arange(len(ix))[:,None],perm]
        np.testing.assert_array_equal(expected,q['ids'])
        correct={k:{} for k in ('Teacher','Student')}
        for k,ref in score['reads'][name].items():
            with np.load(out/(name+'-'+k+'.npz')) as data:
                assert (expected.reshape(-1,16)==data['pieces']).all(1).mean()==ref
                for j in data.files:
                    if j=='pieces':continue
                    label=j[:7]
                    method=j[7:]
                    rates,hits=solve(data[j],perm)
                    z=results[label]['views'][method]
                    assert z['count']==hits.sum()
                    for a,v in rates.items():assert abs(v-z['rates'][a])<1e-12
                    correct[label][method]=hits
        for label,info in results.items():
            ref=correct[label]['Ordered'].astype(float)
            assert len(info['views'])==len(correct[label])==15
            verify_interval(ref,info['ordered'])
            for k in ('Coin','Average','Cosine','Displaced'):
                verify_interval(ref-correct[label][k],info['contrast'][k])
            ok=ref.mean()>=.2 and score['reads'][name]['Ordered']>=.95
            ok=ok and info['views']['Ordered']['rates']['edges']>=.4
            ok=ok and all(g['mean']>0 for g in info['contrast'].values())
            limits=all(g['ci95'][0]>0 for g in info['contrast'].values())
            assert info['decision']==('negative' if not ok else 'success' if limits else 'inconclusive')
        print(name,'checked all thirty rankings')
    assert score['decision']==score['results']['Contiguous']['Teacher']['decision']


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))

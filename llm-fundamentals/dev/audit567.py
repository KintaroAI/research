"""F567. Verify source bytes, all counterfactual prompts and block uncertainty."""
from pathlib import Path
import hashlib
import sys
import numpy as np
from audit558 import combine,near,eq,load,digest
from audit564 import price


def audit(out,root):
    setup=load(out/'setup.json')
    r=load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    base=root/'exp_00257/001_corpus'
    pieces=[bytes.fromhex(p) for p in load(base/'pieces.json')]
    for i,(name,n) in enumerate([('Stories',2048),('Plays',704)]):
        assert r['files'][name]==digest(out/(name+'.npz'))
        f=dict(np.load(out/(name+'.npz')))
        if i==0:
            raw=np.fromfile(base/'report.bin',dtype='<u2')
        else:
            from tokenizers import Tokenizer
            text=(Path(__file__).resolve().parent/'data/tinyshakespeare/input.txt').read_bytes()
            tok=Tokenizer.from_file(str(base/'tokenizer.json'))
            raw=np.array(tok.encode(text.decode(),add_special_tokens=False).ids,dtype='<u2')
            assert b''.join(pieces[k] for k in raw)==text
        x=np.stack([raw[t-15873:t+512] for t in range(32768,32768+512*n,512)])
        truth=raw[32768:32768+512*n]
        eq(truth,f['target'].reshape(-1))
        size=sum(len(pieces[k]) for k in truth)
        assert setup['streams']['bytes'][name]==size
        price(f,x,np.full(n,512))
        for k in ('Adjacent','Displaced'):
            h=hashlib.sha256()
            for m,row in enumerate(x):
                for j,t in enumerate(range(15873,16385,32)):
                    a=(max(0,min(15616,int(f['address'][m,j])//8*8-60))+7808)%15617
                    if k=='Adjacent':
                        a=t-160
                    h.update(row[a:a+128].tobytes())
                    h.update(row[t-32:t+32].tobytes())
            assert str(f[k+'Read_sequence'])==h.hexdigest()
            cost=(f[k+'Read_norm']-f[k+'Read_target'].astype(float))/np.log(2)
            near(cost,f[k+'Read'])
            read=combine(f['Local96'],cost)
            local=f['Local']
            price2=np.where(f['History_calls'].repeat(32,1),read,local)
            near(f[k],combine(local,price2,.125,128))
        g=r['results'][name]
        assert g['work']==n*16*126 and g['keys']==n*1024
        v={}
        for key,t in g['table'].items():
            x=f[key]
            v[key]=x.reshape(n,512).mean(1)
            d=x-f['Local']
            near([x.mean(),x.sum()/size,d.max(),-d.mean(),(f['Local512']-x).mean()],
                 [t['cost'],t['bpb'],t['peak'],t['gain'],t['vs512']])
            assert (d.sum(1)>1.e-9).sum()==t['harmed']
            if 'calls' in t:
                assert f.get(key+'_calls',f['History_calls']).sum()==t['calls']
        rng=np.random.default_rng(5671+i)
        idx=rng.integers(n,size=(5000,n//64),dtype='i4')
        a=v['History']
        d=dict(gain=v['Local']-a,displaced=v['Displaced']-a,adjacent=v['Adjacent']-a,
               safe=v['Local512']-a,skips=1-f['History_calls'].reshape(n,16).mean(1),
               always=v['Local']-v['Always'],equal=v['Local']-v['Equal'])
        for k,x in d.items():
            win=np.stack([np.roll(x,-j) for j in range(64)]).mean(0)
            vals=win[idx].mean(1)
            near(g['ci'][k],[x.mean(),*np.percentile(vals,[2.5,97.5])])
        for test,limits in [('value',dict(gain=.001,displaced=.0005,adjacent=.0005)),
                            ('safety',dict(safe=-.005)),('budget',dict(skips=.4))]:
            ok=all(d[k].mean()>=v for k,v in limits.items())
            sure=all(g['ci'][k][1]>0 if test=='value' else g['ci'][k][1]>=v for k,v in limits.items())
            assert g['decisions'][test]==('negative' if not ok else 'success' if sure else 'inconclusive')
        print(name,'CPU checked byte counts, prompts, mixtures, bootstrap and decisions')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:3]))

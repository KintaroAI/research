"""F459. Is an intervention for name recall safe on continuous language?"""
import sys
from pathlib import Path
import numpy as np
import torch
import recsa_unseen as previous
import recsa_types as task
from recsa_types import ARMS,WINDOWS,dist
from subword_common import HERE,digest,load,write,observations,stream

SPEC = HERE.parent/'tasks/00447-recsa-ordinary.json'
MODULES = previous.MODULES+['recsa_types','recsa_ordinary','test_recsa_ordinary','audit459']
CASES = previous.before.CASES


def status(preserved,overall,names,rate=0.):
    if not preserved or overall[0]>.002 or names[0]>.05 or rate>.15:
        return 'negative'
    return 'success' if overall[-1]<=.002 and names[-1]<=.05 else 'inconclusive'


def identities():
    ok = [.002,0,.002]
    high = [.05,0,.05]
    assert status(True,ok,high,.15)=='success'
    assert status(False,ok,high)=='negative' and status(True,ok,high,.151)=='negative'
    assert status(True,ok,[.001,0,.051])=='inconclusive'
    assert status(True,high,high)=='negative' and status(True,ok,[.051,0,.052])=='negative'
    x = torch.tensor([[.3,.1,.6],[.9,.01,.09]],dtype=torch.double)
    flag = torch.tensor([True,True,False])
    for weight in (0.,.15,.5,1.):
        (a,b,all_,typed,light),m = task.mix(x,x.flip(1),flag,torch.tensor([[weight]],dtype=x.dtype))
        torch.testing.assert_close(typed[:,flag].sum(1),m[:,0])
        torch.testing.assert_close(typed[:,~flag],a[:,~flag])
        torch.testing.assert_close(all_.sum(1),torch.ones_like(m[:,0]))
        if not weight:
            torch.testing.assert_close(typed,a)


def report(d,flag):
    actual = d['target']
    inside = flag[actual]
    triggers = d['mass']>=.10
    by = {}
    for name in CASES:
        by[name] = {k:int(previous.test.ev.wins(dict(scores=d[name+'_'+k])).sum()) for k in ARMS}
        by[name]['triggers'] = int((d[name+'_mass']>=.10).sum())
    rng = np.random.default_rng(4591)
    selections = rng.integers(WINDOWS,size=(5000,WINDOWS))

    def interval(delta,mask):
        s,count = (delta*mask).sum(1),mask.sum(1)
        means = s[selections].sum(1)/count[selections].sum(1)
        return [float(s.sum()/count.sum()),*np.quantile(means,[.025,.975]).tolist()]

    result = {}
    for i,k in enumerate(ARMS):
        delta = d['loss'][:,:,i]-d['loss'][:,:,0]
        keep = all(10*by[n][k]>=9*by[n]['Copy' if n.startswith('Gap') else 'Recent'] for n in CASES)
        overall = interval(delta,np.ones_like(inside))
        names = interval(delta,inside)
        tag = status(keep,overall,names,triggers.mean() if k=='Selective' else 0.)
        result[k] = dict(bits=float(d['loss'][:,:,i].mean()),correct=int((d['top'][:,:,i]==actual).sum()),
           overall=overall,names=names,other=interval(delta,~inside),keep=keep,
           tail=float(np.quantile(np.maximum(delta,0),.99)),maximum=float(delta.max()),
           harmed=int((delta>2).sum()),decision=tag if i>1 else 'reference')
    return dict(report=result,paired=by,triggers=int(triggers.sum()),inside=int(inside.sum()),
                possible=int((triggers&inside).sum()),records=len(d['keys']),
                near=int(d['near'].sum()),remote=int(d['remote'].sum()),
                chosen=int((triggers*(d['near']+d['remote'])).sum()),decision=result['Typed']['decision'])


def qualify(reader,lex,predictor,x,subset,old):
    identities()
    for n in CASES:
        task.paired(reader,old,n,subset,384)
    for row in x[:2]:
        scores = task.retrieve(row,lex,predictor,True)
        a,b = task.splice(row,scores)
        copy = row.copy()
        copy[task.STOP[57]+1:] = (copy[task.STOP[57]+1:]+135)%10000
        alt = task.retrieve(copy,lex,predictor)
        recent,changed = task.splice(copy,alt)
        for u,v in [(recent,a),(changed,b),(scores['pos'],alt['pos']),(scores['w'],alt['w'])]:
            np.testing.assert_allclose(u[:58],v[:58],atol=1e-6)
        s = task.ordinary(reader,row,scores,subset)
        assert np.isfinite(s['loss']).all()
    fill = np.flatnonzero(lex['labels']==0)[0]
    empty = np.full_like(row,fill)
    missing = task.retrieve(empty,lex,predictor)
    assert not missing['w'].any()
    np.testing.assert_array_equal(*task.splice(empty,missing))
    return observations(SPEC,dict(archives=(0,4),answers=(0,4),rolling=(0,6),
                                   isolation=(0,2),mass=(0,4),threshold=(0,4)))


def main(mode,out,*args):
    setup,_,models = dist.sources(SPEC,MODULES,*args[:-7])
    f441,f452 = args[-5],args[-1]
    for label,folder in [('f441',f441),('f452',f452)]:
        check = load(folder/'verified.json')
        prior = load(folder/'setup.json')
        assert check==load(folder/'scores.json') and check['setup']==digest(folder/'setup.json')
        assert all(setup['code'][k]==v for k,v in prior['code'].items())
        assert check['raw']==digest(folder/'outputs.npz')
        setup[label] = digest(folder/'verified.json')
        if label=='f441':
            assert check['training']['weights'][-1]==digest(folder/'lookup-8192.pt')
            assert prior['pairs']==digest(folder/'pairs.npz')
    assert prior['f441']==setup['f441']
    lex = dict(np.load(f441/'pairs.npz'))
    predictor = previous.earlier.embed(f441)
    reader = models['Learned']
    flag = lex['labels']>0
    assert flag.sum()==404
    subset = torch.as_tensor(flag,device='cuda')
    text = stream(args[0],'report')[:WINDOWS*16385].reshape(WINDOWS,16385)
    old = np.load(f452/'outputs.npz')
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        setup['observations'] = qualify(reader,lex,predictor,text,subset,old)
        write(out/'setup.json',setup)
        print('Recovered paired scores and passed every-position controls.')
        return
    gate = load(out/'setup.json')
    assert all(gate[k]==v for k,v in setup.items()) and all(o['value']==0 for o in gate['observations'])
    results = []
    for i,x in enumerate(text):
        rec = task.retrieve(x,lex,predictor)
        results.append(task.ordinary(reader,x,rec,subset))
        if (i+1)%12==0:
            print(mode,'ordinary',i+1,flush=True)
    data = task.collect(results)
    for name in CASES:
        raw = task.paired(reader,old,name,subset,384)
        data.update({name+'_'+k:v for k,v in raw.items()})
    path = out/'outputs.npz'
    if mode=='verify':
        saved = np.load(path)
        assert set(saved.files)==set(data)
        for k,v in data.items():
            np.testing.assert_array_equal(saved[k],v)
    else:
        assert mode=='run'
        np.savez(path,**data)
    stats = report(data,flag)
    write(out/('verified.json' if mode=='verify' else 'scores.json'),
          dict(stats,setup=digest(out/'setup.json'),raw=digest(path)))
    print(stats['paired'],stats['decision'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))

"""F473. Paired time for sampled generation and a sustained rolling tree."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_rolling as previous
import recsa_rolltime as bench
from subword_common import HERE,load,digest,write,stream,observations


SPEC = HERE.parent/'tasks/00461-recsa-sampled.json'
MODULES = previous.MODULES+['recsa_rolltime','recsa_sampled','test_recsa_sampled','audit473']
CASES = [(n,256,468000+8*i) for i,n in enumerate(previous.NS[:-1])]+[
         (131072,256,473001),(262144,256,473002),(262144,2048,468032)]


def tag(xs):
    assert len(xs)==2 and all(len(r)==6 for r in xs)
    pair = [[a>=1.10,b>=1.10] for a,b in zip(*xs)]
    last = all(all(r) for r in pair[4:])
    tested = [str(n) for n,_,_ in CASES[:6]]
    start = next((int(tested[i]) for i in range(6) if all(all(q) for q in pair[i:])),None)
    status = 'success' if last else 'negative' if any(not any(r) for r in pair[4:]) else 'inconclusive'
    return dict(decision=status,crossing=start)


def controls():
    good,bad = [1.1]*6,[1.099]*6
    assert tag([good,good])==dict(decision='success',crossing=1024)
    assert tag([bad,bad])['decision']=='negative'
    assert tag([good,bad])['decision']=='inconclusive'
    assert tag([bad[:4]+good[4:],good])['crossing']==131072
    for j in range(2):
        assert [bench.order(i+j)[0] for i in range(8)]==list(bench.order(j))*4


def report(series):
    times = []
    for sweep,table in enumerate(series):
        times.append({label:bench.costs(table[label],i+sweep)
                      for i,(n,k,_) in enumerate(CASES) for label in [str(n) if k==256 else 'long']})
    ratios = [[one[str(n)]['wall'] for n,_,_ in CASES[:6]] for one in times]
    return dict(tag(ratios),times=times)


def sources(args):
    setup,models = previous.sources(SPEC,MODULES,*args[:-1])
    root = args[-1]
    orig = load(root/'setup.json')
    assert all(setup['code'][k]==v for k,v in orig['code'].items())
    r = load(root/'verified.json')
    assert r['decision']=='success' and load(root/'scores.json')==r
    assert digest(root/'setup.json')==r['setup'] and digest(root/'outputs.npz')==r['raw']
    setup['f468'] = digest(root/'verified.json')
    data = torch.tensor(stream(args[0],'report')[:262144].astype('i8'),device='cuda')[None]
    index = {}
    saved = np.load(root/'outputs.npz')
    for n,k,seed in CASES:
        assert data[:,:n].shape==(1,n) and k<n
        if seed in (473001,473002):
            continue
        item = r['table'][str(n)]['windows'][0]
        assert seed==item['seed'] and item['start']==0
        assert item['prompt']==bench.fingerprint([data[:,:n-k+1]])
        values = saved[f'{n}_0_compact'].tolist()
        assert len(values)==k
        index[(n,k)] = dict(ids=values,prompt=item['prefix'],tail=item['suffix'])
    return setup,models,data,index


def verify(fixed,result):
    v = result['Learned']
    assert all(v[k]==value for k,value in fixed.items())


def main(mode,out,*args):
    setup,models,data,old = sources(args)
    out.mkdir(exist_ok=True,parents=True)
    device = setup['device_id']
    if mode=='preflight':
        controls()
        n,k,seed = CASES[0]
        anchor,_ = bench.run(models,data[:,:n],k,seed,0,device,False)
        verify(old[(n,k)],anchor)
        gate = observations(SPEC,dict(stored=(0,len(old)),windows=(0,len(CASES)),advance=(0,2),
                                      storage=(0,2),timing=(0,8),decision=(0,4)))
        write(out/'setup.json',dict(setup,anchor=anchor,observations=gate))
        print('Fixed dense and rolling tree matched eager states and F468 samples.')
        return
    spec = load(out/'setup.json')
    assert all(spec[k]==v for k,v in setup.items()) and all(o['value']==0 for o in spec['observations'])
    fresh = mode=='run'
    assert fresh or mode=='verify'
    series,records = [],{}
    for sweep in range(2 if fresh else 1):
        current = {}
        for j in range(7)[::1 if sweep==0 else -1]:
            n,k,seed = CASES[j]
            name = 'long' if k>256 else str(n)
            rec,log = bench.run(models,data[:,:n],k,seed,j+sweep,device,fresh)
            if (n,k) in old:
                verify(old[(n,k)],rec)
            if j==0:
                assert rec==spec['anchor']
            if sweep==0:
                records[name] = rec
            else:
                assert records[name]==rec
            current[name] = log
            torch.cuda.empty_cache()
            print(mode,sweep,name,bench.costs(log,j+sweep) if fresh else 'equal')
        series.append(current)
    path = out/'measurements.json'
    if fresh:
        write(path,dict(series=series,records=records))
    else:
        stored = load(path)
        assert records==stored['records']
        series = stored['series']
    result = dict(report(series),raw=digest(path),setup=digest(out/'setup.json'))
    print(mode,result['decision'],result['crossing'])
    write(out/('scores.json' if fresh else 'verified.json'),result)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))

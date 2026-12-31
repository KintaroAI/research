"""F458. End-to-end cached incremental execution with F456 readers."""
from pathlib import Path
from statistics import median
import sys

import torch
import recsa_append as first
from recsa_step import order,compare,MODES,ARMS
from subword_common import HERE,load,write,stream,digest,observations


SPEC = HERE.parent/'tasks/00446-recsa-latency.json'
MODULES = first.MODULES+['recsa_step','recsa_latency','test_recsa_latency','audit458']
NS = (1024,8192,32768,65536,131072,262144)


def decision(ratios):
    assert len(ratios)==2 and all(len(row)==len(NS) for row in ratios)
    ok = [[ratio>=1.10 for ratio in pair] for pair in zip(*ratios)]
    onset = next((n for i,n in enumerate(NS) if all(map(all,ok[i:]))),None)
    passed = all(map(all,ok[-2:]))
    tag = 'success' if passed else 'negative' if not all(map(any,ok[-2:])) else 'inconclusive'
    return dict(decision=tag,crossing=onset)


def summary(records):
    result = {}
    for mode in MODES:
        rows = []
        for series in records:
            current = {}
            for n in NS:
                info = series[str(n)]
                assert info['before']==info['after'] and len(info['before'])==1
                items = info[mode]
                assert len(items)==8 and [x['first'] for x in items]==[items[0]['first'],items[1]['first']]*4
                assert set(x['first'] for x in items)==set(ARMS)
                by = {name:{k:median([x['pairs'][name][k] for x in items])
                            for k in ('event','wall')} for name in ARMS}
                current[str(n)] = dict(by,ratio=by['Dense']['wall']/by['Learned']['wall'])
            rows.append(current)
        tag = decision([[row[str(n)]['ratio'] for n in NS] for row in rows])
        result[mode] = dict(tag,times=rows)
    return result


def identities():
    good,poor = [1.1]*6,[1.099]*6
    assert decision([good,good])==dict(decision='success',crossing=1024)
    assert decision([poor,poor])['decision']=='negative'
    assert decision([good,poor])['decision']=='inconclusive'
    assert decision([poor[:4]+good[4:],good])==dict(decision='success',crossing=131072)
    assert [order(i)[0] for i in range(8)]==list(ARMS)*4
    samples = [dict(first=order(i)[0],pairs={k:dict(event=i+1,wall=(i+1)*f)
                   for k,f in zip(ARMS,(1.4,1.0))}) for i in range(8)]
    curves = summary([{str(n):dict(Eager=samples,Graph=samples,before=[1],after=[1]) for n in NS}]*2)
    for v in curves.values():
        assert v['decision']=='success' and abs(v['times'][0]['1024']['ratio']-1.4)<1.e-7


def verify_source(args):
    setup,_,models = first.sources(SPEC,MODULES,*args[:-1])
    root = args[-1]
    old = load(root/'setup.json')
    score = load(root/'verified.json')
    assert score==load(root/'scores.json') and score['setup']==digest(root/'setup.json')
    assert score['raw']==digest(root/'outputs.npz')
    assert all(setup['code'][k]==v for k,v in old['code'].items())
    for arm in ARMS:
        assert score[arm]['decision']=='success'
        assert all(score[arm][str(n)]['passed'] for n in first.TEST)
    setup['f456'] = digest(root/'verified.json')
    text = stream(args[0],'report')
    data = torch.tensor(text[:NS[-1]].astype('i8'),device='cuda').unsqueeze(0)
    for n in NS:
        assert torch.equal(data[0,:n],torch.tensor(text[:n].astype('i8'),device='cuda'))
    return setup,models,data


def main(mode,out,*args):
    setup,models,x = verify_source(args)
    out.mkdir(exist_ok=True,parents=True)
    device = setup['device_id']
    if mode=='preflight':
        identities()
        small,_ = compare(models,x[:,:1024],0,device,False)
        gate = observations(SPEC,dict(fidelity=(0,8),text=(0,6),cache=(0,2),
                                      graph=(0,2),sample=(0,8),threshold=(0,4)))
        write(out/'setup.json',dict(setup,small=small,observations=gate))
        print('F456, input sensitivities, cache poisoning and verdicts passed')
        return
    assert mode in ('run','verify')
    fresh = mode=='run'
    old = load(out/'setup.json')
    assert all(old[k]==v for k,v in setup.items()) and all(x['value']==0 for x in old['observations'])
    fingerprints = {}
    timings = []
    for sweep in range(2 if fresh else 1):
        chart = {}
        for j,n in enumerate(NS[::1 if sweep==0 else -1]):
            state,times = compare(models,x[:,:n],NS.index(n)+sweep,device,fresh)
            if n==1024:
                assert state==old['small']
            if sweep==0:
                fingerprints[str(n)] = state
            else:
                assert state==fingerprints[str(n)]
            chart[str(n)] = times
            torch.cuda.empty_cache()
            print(mode,sweep,n,flush=True)
        timings.append(chart)
    path = out/'measurements.json'
    if fresh:
        write(path,dict(timings=timings,hashes=fingerprints))
    else:
        log = load(path)
        assert log['hashes']==fingerprints
        timings = log['timings']
    results = summary(timings)
    write(out/('scores.json' if fresh else 'verified.json'),dict(
        results,setup=digest(out/'setup.json'),raw=digest(path),decision=results['Graph']['decision']))
    print({k:v['decision'] for k,v in results.items()})


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))

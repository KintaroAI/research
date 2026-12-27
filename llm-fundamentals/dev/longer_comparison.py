"""F00063. Compare every new local predictor for 32 excerpts."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import all_phases as short
from all_phases import f60

AGE = 32
FRESH = (2811,2821,2831,2841)
STAGES = (('original','shifted','confirm2781','confirm2791'),
          tuple('trial'+str(n) for n in FRESH), ('ordered','stories'))


class Alarm:
    def __init__(self):
        self.counts = np.full((27,27),.5)
        self.copies = np.zeros((AGE,27,27))
        self.savings = np.zeros(AGE)
        self.t, self.first = 0,None

    def observe(self,row):
        events = f60.pairs(row)
        baseline = f60.bits(self.counts,events)
        self.t += 1
        if self.t>short.BURN:
            slot = (self.t-short.BURN-1)%AGE
            self.copies[slot] = self.counts*(short.MASS/self.counts.sum())
            self.savings[slot] = 0.
            n = min(AGE, self.t-short.BURN)
            copies = self.copies[:n]
            logp = np.log2(copies)-np.log2(copies.sum(2,keepdims=True))
            self.savings[:n] += baseline + (logp*events).sum((1,2))
            if self.first is None and self.savings.max()>short.THRESHOLD:
                self.first = self.t
            copies += events
        self.counts += events
        return float(self.savings.max())


def track(detector,rows):
    """Store each row by age, youngest first, without affecting the alarm."""
    trace = np.empty((len(rows),AGE))
    for i,row in enumerate(rows):
        detector.observe(row)
        slot=(detector.t-short.BURN-1)%AGE
        trace[i]=detector.savings[(slot-np.arange(AGE))%AGE]
    assert detector.counts.sum()==729*.5+detector.t*128
    assert np.isfinite(trace).all()
    return trace


def compare(values, boundary, first):
    def metrics(x):
        result = short.summary(x.max(1), boundary)
        fired = result['first']
        result['age'] = int(x[fired-1].argmax())+1 if fired else None
        return result
    current = metrics(values)
    assert current['first']==first
    return dict(current=current,short=metrics(values[:,:16]))


def schedule(name):
    if name.startswith('trial'):
        return int(name[5:]),('SG','GS'),range(1)
    return short.schedule(name)


def match(whole, previous):
    at = (np.arange(len(previous))[:,None]-128-np.arange(16)[None,:])%16
    short_history = np.take_along_axis(previous[:,17:33],at,axis=1)
    np.testing.assert_array_equal(short_history,whole[:,:16])


def stage(name,train,archive,log,checking):
    seed,keys,cuts = schedule(name)
    streams,order = f60.batches(train,seed)
    old = archive['stages'].get(name)
    if old:
        assert old['order']==order
    metrics, records, error = {},{},0.
    for key in keys:
        prefix = np.empty((f60.N,AGE))
        stem = Alarm()
        seen=0
        index = f'{name}-{key}-prefix'
        change = streams[key[1]][:f60.TAIL]
        for trim in reversed(cuts):
            tag = f'{name}-{key}-{trim}'
            boundary = f60.N-trim
            prefix[seen:boundary] = track(stem,streams[key[0]][seen:boundary])
            seen=boundary
            detector=deepcopy(stem)
            tail=track(detector,change)
            whole=np.vstack((prefix[:boundary],tail))
            result=compare(whole,boundary,detector.first)
            if old:
                match(whole,np.vstack((log[index][:boundary],log[tag])))
                expected=old['cases'][tag]['current']
                assert all(v==expected[k] for k,v in result['short'].items() if k!='age')
            if checking:
                from check_longer_comparison import verify
                error=max(error,verify(train,key,seed,order,boundary,whole,trim==0))
            metrics[tag]=result
            records[tag]=tail
        assert seen==f60.N
        records[index]=prefix
    passed=all(r['current']['passed'] for r in metrics.values())
    print(name,passed,'delays',[r['current']['delay'] for r in metrics.values()],
          'check',error,flush=True)
    return dict(passed=passed,seed=seed,cases=metrics,order=order),records


def experiment(a):
    checking=a.action=='verify'
    archive=json.loads((a.base/'summary.json').read_text())
    assert short.digest(Path(short.__file__))==archive['script']
    train,_,meta=f60.text.corpora()
    assert archive['data']==meta
    if not checking:
        a.out.mkdir(parents=True,exist_ok=True)
        if any(a.out.iterdir()):
            raise FileExistsError('Use a fresh directory')
    result=dict(stages={},data=meta,source=short.digest(a.base/'summary.json'),
                script=short.digest(Path(__file__)),age=AGE,limit=short.THRESHOLD,
                arrays=sum(v.nbytes for v in vars(Alarm()).values() if isinstance(v,np.ndarray)))
    records={}
    with np.load(a.base/'scores.npz') as f:
        for group in STAGES:
            for name in group:
                decision, block=stage(name,train,archive,f,checking)
                result['stages'][name]=decision
                records.update(block)
            if not all(result['stages'][k]['passed'] for k in group):
                break
    result['passed']=all(result['stages'].get(k,{}).get('passed',False)
                         for group in STAGES[:2] for k in group)
    if checking:
        assert result==json.loads((a.out/'summary.json').read_text())
        with np.load(a.out/'scores.npz') as f:
            assert set(f.files)==set(records)
            for name,v in records.items():
                np.testing.assert_array_equal(v,f[name])
    else:
        f60.te.save_json(a.out,result)
        np.savez_compressed(a.out/'scores.npz',**records)
    print('Shuffled decision',result['passed'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for flag in ('base','out'):
        cli.add_argument('--'+flag,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from longer_page import render
        render(args.out)
    else:
        experiment(args)

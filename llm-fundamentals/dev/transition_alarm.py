"""F00060. Can two small learners detect a change that loss alone misses?"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import matched_text as text
import tiny_experts as te

ALPHABET = b' abcdefghijklmnopqrstuvwxyz'
LOOKUP = np.full(256, -1, np.int64)
LOOKUP[list(ALPHABET)] = np.arange(27)
PERIOD, BURN, THRESHOLD, MASS = 16, 128, 64., 512.
N = 6144
TAIL = 32
COLUMNS = ('slow', 'gain0', 'gain1', 'sum0', 'sum1')


def pairs(row):
    """Context and target identities for a single excerpt, including spaces."""
    codes = LOOKUP[row]
    assert len(codes)==129 and codes.min()>=0
    return np.bincount(27*codes[:-1]+codes[1:],minlength=729).reshape(27,27)


def bits(table, observed):
    logp = np.log2(table) - np.log2(table.sum(1,keepdims=True))
    return -float((observed*logp).sum())


class Alarm:
    def __init__(self):
        self.counts = np.full((27,27),.5)
        self.lanes = [None,None]
        self.total = np.zeros(2)
        self.t = 0
        self.first = None

    def observe(self, row):
        events = pairs(row)
        base = bits(self.counts, events)
        step = [0.,0.]
        for lane in (0,1):
            if self.t>=BURN and self.t%PERIOD==lane*(PERIOD//2):
                self.lanes[lane] = self.counts * (MASS/self.counts.sum())
                self.total[lane] = 0.
            model = self.lanes[lane]
            if model is not None:
                step[lane] = base-bits(model,events)
                self.total[lane] += step[lane]
                model += events
        self.counts += events
        self.t += 1
        if self.first is None and max(self.total)>THRESHOLD:
            self.first = self.t
        return base,*step,*self.total


def batches(train, seed):
    result, orders = {}, {}
    for i,source in enumerate('SGH'):
        arr = np.frombuffer(train[source],np.uint8)
        assert len(arr)==N*128+1
        offsets = (np.arange(N)*128 if seed is None else
                   te.starts(len(arr),N//te.BATCH,seed+i).numpy().ravel())
        np.testing.assert_array_equal(np.sort(offsets),np.arange(N)*128)
        orders[source] = text.digest(offsets.tobytes())
        result[source] = np.lib.stride_tricks.sliding_window_view(arr,129)[offsets]
    return result,orders


def case(stage):
    if stage=='original':
        return te.SEED, ('SG','GS'), range(1)
    if stage=='shifted':
        return 2751, ('SG','GS'), range(16)
    if stage=='ordered':
        return None, ('SG','GS'), range(1)
    assert stage=='stories'
    return te.SEED, ('GH','HG'), range(1)


def decision(boundary, first):
    lag = first-boundary if first is not None else None
    reason = 'missed' if lag is None else 'premature' if lag<=0 else 'detected'
    return dict(first=first,delay=lag,reason=reason,passed=reason=='detected' and lag<=TAIL)


def detect(rows, boundary):
    detector = Alarm()
    values = np.asarray([detector.observe(row) for row in rows])
    assert values.shape==(len(rows),5) and np.isfinite(values).all()
    assert detector.counts.sum()==729*.5+128*len(rows)
    trace = values[:,3:].max(1)
    stats = decision(boundary,detector.first)
    stats.update(boundary=boundary,highest_before=float(max(trace[:boundary])),
                 highest_after=float(max(trace[boundary:])))
    return stats,values


def stage(train, name, verify=None):
    seed,orders,cuts = case(name)
    rows,perms = batches(train,seed)
    metrics, logs, error = {},{},0.
    for key in orders:
        for cut in cuts:
            idx = f'{name}-{key}-{cut}'
            boundary = N-cut
            seq = np.concatenate((rows[key[0]][:boundary],rows[key[1]][:TAIL]))
            result,trace = detect(seq,boundary)
            if verify is not None:
                from check_transition_alarm import independent
                np.testing.assert_array_equal(trace,verify[idx])
                error = max(error,independent(seq,trace,result))
            logs[idx] = trace
            metrics[idx] = result
            print(idx,result,flush=True)
    return dict(cases=metrics,order=perms,passed=all(k['passed'] for k in metrics.values())),logs,error


def experiment(out,checking):
    train,_,meta = text.corpora()
    data = dict(script=text.digest(Path(__file__).read_bytes()),data=meta,
                config=dict(mass=MASS,length=PERIOD,threshold=THRESHOLD,burn=BURN),
                stages={},columns=list(COLUMNS))
    if not checking:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError('Choose a clean folder')
        out.mkdir(parents=True,exist_ok=True)
    source = np.load(out/'scores.npz') if checking else None
    logs,errors = {},{}
    for name in ('original','shifted','ordered','stories'):
        report,block,err = stage(train,name,source)
        data['stages'][name] = report
        logs.update(block)
        errors[name] = err
        if name in ('original','shifted') and not report['passed']:
            break
    data['passed'] = all(data['stages'].get(k,{}).get('passed') for k in ('original','shifted'))
    if checking:
        assert set(source.files)==set(logs)
        assert json.loads((out/'summary.json').read_text())==data
        print(len(logs),'checked, maximum independent errors',errors)
        source.close()
    else:
        te.save_json(out,data)
        np.savez_compressed(out/'scores.npz',**logs)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    cli.add_argument('--out',type=Path,required=True)
    a=cli.parse_args()
    if a.action=='page':
        from transition_page import render
        render(a.out)
    else:
        experiment(a.out,a.action=='verify')

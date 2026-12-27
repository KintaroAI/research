"""F00081. Measure whether even the best available branch is struggling."""
from collections import deque
import math

import numpy as np


class Gate:
    def __init__(self):
        self.loss=deque(maxlen=132)
        self.step=0
        self.streak=0
        self.first=None

    def observe(self,loss):
        if not math.isfinite(loss):
            raise ValueError('A finite excerpt loss is required')
        self.loss.append(float(loss))
        self.step+=1
        if len(self.loss)<132:
            return 0.
        seq=list(self.loss)
        base=sum(seq[:128])/128
        sd=math.sqrt(sum((x-base)**2 for x in seq[:128])/128)
        excess=sum(seq[128:])/4 - (base+max(.1,3*sd))
        self.streak=self.streak+1 if excess>0 else 0
        if self.streak==4 and self.first is None:
            self.first=self.step
        return excess


def read(folder,key):
    with np.load(folder/f'{key}-winner.npz') as z:
        return np.minimum(z['live'],z['saved'])


def evaluate(values):
    gate=Gate()
    margins=np.array([gate.observe(v) for v in values])
    # Independent batch check on the exact same causal windows.
    rows=np.lib.stride_tricks.sliding_window_view(values,132)
    past=rows[:,:128]
    alt=rows[:,128:].mean(1)-past.mean(1)-np.maximum(.1,3*past.std(1))
    np.testing.assert_allclose(margins[131:],alt,atol=1e-12,rtol=0)
    hits=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(alt>0,4).all(axis=1))
    first=int(hits[0])+135 if len(hits) else None
    assert first==gate.first
    return first,margins


def screen(a):
    checks={}
    passed=True
    for key in ('SG','GS'):
        prefix=read(a.base,key)
        streams=dict(base=prefix,second=read(a.second,key),ordered=read(a.ordered,key),
                     plain=np.r_[prefix,read(a.plain,key)],altered=np.r_[prefix,read(a.altered,key)])
        rows={}
        for name,v in streams.items():
            first,margin=evaluate(v)
            offset=len(prefix) if name in ('plain','altered') else 0
            delay=first-offset if first else None
            ok=delay is not None and 0<delay<=16 if name=='altered' else first is None
            passed &= ok
            rows[name]=dict(rows=len(v),offset=offset,first=first,delay=delay,passed=ok,
                    positive=int((margin>0).sum()),peak=float(margin.max()),
                    start=margin[offset:offset+16].tolist() if offset else [])
        checks[key]=rows
    return dict(passed=passed,checks=checks)

"""F00076. Independently traverse each compact image and reproduce the mixture."""
import json
import math

import numpy as np

import matched_text as mt
from check_packed_branches import views, scalar


def combine(one,two):
    prev=(.5,.5)
    for a,b in zip(one,two,strict=True):
        x,y=prev[0]*a,prev[1]*b
        total=x+y
        yield prev[1],-math.log2(total),-math.log2(.5*(a+b))
        prev=((255*x+y)/(256*total),(255*y+x)/(256*total))


def audit(out):
    s=json.loads((out/'summary.json').read_text())
    _,tests,_=mt.corpora()
    files={k:(out/(k+'.bin')).read_bytes() for k in s['trees']}
    for k,raw in files.items():
        assert mt.digest(raw)==s['trees'][k]['digest']
    for k,charge in s['bytes'].items():
        assert charge==sum(len(v) for name,v in files.items() if name.startswith(k))+(0 if k=='Pooled' else 8)
        assert charge<=3_883_640
    details={}
    for key,case in s['cases'].items():
        width=int(key.split('-')[0])
        order=key[-1]+('G' if key[-1]=='S' else 'S')
        raw=b''.join(tests[order[j%2]][j//2*width:(j//2+1)*width]
                     for j in range(131072//width))
        assert mt.digest(raw)==case['raw']
        scores={}
        with np.load(out/(key+'.npz')) as log:
            err={}
            def check(k,x):
                err[k]=float(np.max(np.abs(x-log[k])))
                assert err[k]<1e-10,(k,err[k])
            for k,blob in files.items():
                levels=views(blob)
                scores[k]=np.fromiter((scalar(levels,raw[i:i+9],i%1024==0)[0]
                                        for i in range(len(raw)-8)),float)
                check(k,-np.log2(scores[k]))
            for pair in ('Detected','Exact'):
                p,loss,equal=np.asarray(list(combine(scores[pair+'1'],scores[pair+'2']))).T
                check(pair+'Prior',p)
                check(pair,loss)
                check(pair+'Equal',equal)
            details[key]=dict(errors=err,rows=len(raw)-8,trees=len(files))
        print('Checked',key,max(err.values()),flush=True)
    payload=json.dumps(details,indent=2,allow_nan=False)+'\n'
    target=out/'audit.json'
    if target.exists():
        assert payload==target.read_text()
    else:
        target.write_text(payload)

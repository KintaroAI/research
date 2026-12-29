"""F213. Train on local full-resolution blocks at one selected layer."""
from functools import partial
import gc
from pathlib import Path
import sys
from types import MethodType
from unittest.mock import patch

import torch
import torch.nn.functional as F
import branch_pilot as pilot
from crossed_graph import digest, write
import local_span
import span_probe

SPEC=pilot.op.cost.HERE.parent/'tasks/00201-branch-bridge.json'
ARMS=('Narrow','Bridge','Local4')
ORIGINAL=pilot.op.model
VERDICT=pilot.verdict
read=pilot.read


def exact(self,x,kind):
    """Erasure affects only remote summaries at the three other layers."""
    if kind not in ('tree','local'):
        raise ValueError(kind)
    z=self.qkv(self.norm1(x))
    x=x+self.out(local_span.span(z,self.prior))
    return x+self.down(F.gelu(self.up(self.norm2(x)),approximate='tanh'))


def install(m,arm,layer):
    if arm not in ARMS or not 1<=layer<=4:
        raise ValueError((arm,layer))
    assert m.branch_arm=='Key' and len(m.layers)==4
    m.bridge_arm=arm
    m.wide_layer=layer
    for i,block in enumerate(m.layers,1):
        if i==layer or arm=='Local4':
            block.prior=1 if arm=='Narrow' else 4
            block.forward=MethodType(exact,block)
    return m


def model(arm,seed,*,layer):
    return install(ORIGINAL('Key',seed),arm,layer)


def layout(arm,t):
    """Single head summed over four layers, including the allocated zero slots."""
    q=local_span.cost(t,1 if arm=='Narrow' else 4)
    n=4 if arm=='Local4' else 1
    # Key has the previous block, all remote slots, and causal current block.
    remote=2*(t//128-1).bit_length()
    return dict(causal=n*q['causal_slots']+(4-n)*t*(128+remote+64.5),
                rectangle=n*q['rectangle_per_head']+(4-n)*t*(256+remote))


def inputs(cache,old,timing,small,probe):
    assert read(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    meta=pilot.inputs(cache,old,timing)
    assert all(read(small/'setup.json')[k]==v for k,v in meta.items())
    baseline=read(small/'verified.json')
    assert baseline['success']
    prev=read(probe/'verified.json')
    assert prev['setup']==digest(probe/'setup.json')
    check=read(probe/'setup.json')
    assert check['spec_sha256']==digest(span_probe.SPEC)
    assert check['code']==pilot.op.search_routes.sources(*check['code'])
    assert span_probe.compare(prev['records'])==prev['summary']
    layer=int(prev['summary']['choice'][-1])
    meta['source'].update(pilot.op.search_routes.sources('local_span','branch_bridge','crossed'))
    meta.update(spec_sha256=digest(SPEC),qualified=digest(small/'verified.json'),
                probe=digest(probe/'verified.json'),layer=layer,
                lanes={a:layout(a,8192) for a in ARMS})
    return meta


def with_reference(baseline,rows,bigram):
    """Use original Dense and Key rows without recomputing their timings."""
    merged=dict(rows)
    for a in ('Dense','Key'):
        merged[a]={k:v for k,v in baseline[a].items() if k not in ('speed','learned','fast')}
    return VERDICT(merged,bigram)


def main(mode,out,cache,old,timing,small,probe):
    if not __debug__:
        raise RuntimeError('checks required')
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True,parents=True)
    with pilot.native.native(), patch.object(pilot,'ARMS',ARMS):
        evidence=inputs(cache,old,timing,small,probe)
        valid=pilot.base.rows(cache,'validation')
        assert valid.shape==(64,8193)
        make=partial(model,layer=evidence['layer'])
        with patch.object(pilot.op,'model',make):
            if mode!='preflight':
                setup=read(out/'setup.json')
                assert all(setup[k]==v for k,v in evidence.items())
            if mode=='verify':
                original=read(small/'verified.json')['rows']
                with patch.object(pilot,'verdict',partial(with_reference,original)):
                    pilot.verify(out,evidence,valid)
                verdict=read(out/'verified.json')
                for a in ('Dense','Key'):
                    assert verdict['rows'][a]==original[a]
                row=verdict['rows']['Bridge']
                verdict['decision']='success' if row['fast'] and row['learned'] else 'negative'
                verdict['setup']=digest(out/'setup.json')
                return write(out/'verified.json',verdict)
            data=pilot.base.rows(cache,'train')
            assert data.shape==(200000,8193)
            if mode=='preflight':
                return pilot.preflight(out,evidence,data,valid)
            assert mode=='run'
            for arm in ARMS:
                pilot.fit(out,arm,pilot.SEED,evidence,data,valid)
                gc.collect()
                torch.cuda.empty_cache()


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))

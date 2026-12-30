"""F423. Measure all hidden states, including construction and rotary work."""
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import recsa_core as core
import recsa_walk as fast
from walk_checks import rotations
from subword_common import stream

LENGTHS = (1024,4096,8192,16384,32768)


def reference(model,ids,pools):
    x = model.table(ids)
    for layer,pool in zip(model.layers,pools,strict=True):
        q,k,v = core.qkv(layer,x)
        y = core.sparse(q,k,v,model.rot,pool,8,8)
        x = core.update(layer,x,y)
    return model.norm(x)


def measure(fn,repeats=3):
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(repeats):
        fn()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)/repeats,torch.cuda.max_memory_allocated()-baseline


def play(tasks, reverse=False, measure_fn=measure):
    log = {k:[] for k in tasks}
    for fn in tasks.values():
        for _ in range(5):
            fn()
    for i in range(12):
        for name in (reversed(tasks) if (i+reverse)%2 else tasks):
            log[name].append(measure_fn(tasks[name]))
    return log


def summarize(record):
    table = {}
    for n,data in record.items():
        cells = {}
        for name,raw in data.items():
            a = np.array(raw)
            assert a.shape==(12,2) and (a>0).all()
            t = float(np.median(a[:,0]))
            cells[name] = dict(ms=t,peak=int(a[:,1].max()),per_second=1000/t,
                               tokens_per_second=1000*int(n)/t)
        for name,cell in cells.items():
            cell['speedup'] = cells['Dense']['ms']/cell['ms']
        table[n] = cells
    return table


def verdict(fidelity, first, second):
    def decide(ref,threshold,n):
        outcomes = [row[str(n)][ref]['ms']>=threshold*row[str(n)]['Fused']['ms']
                    for row in (first,second)]
        if not fidelity or not any(outcomes):
            return 'negative'
        return 'success' if all(outcomes) else 'inconclusive'
    return decide('Reference',2.,1024), decide('Dense',1.1,32768)


def counts(n):
    q = np.arange(n)
    valid = np.zeros(n,dtype=int)
    kept = np.zeros(n,dtype=int)
    depth = 1
    while 64*8**(depth-1)<n:
        depth += 1
    for level in range(depth):
        nodes = q//(8**level)
        count = np.minimum(nodes//8,7)*8 + nodes%8+1
        valid += count
        kept += count-(np.minimum(count,8) if level else 0)
    return dict(depth=depth,valid=float(valid.mean()),last=int(valid[-1]),entries=int(kept[-1]),
                padded=64*depth,dense=(n+1)/2)


@torch.no_grad()
def suite(model,pools,f257,reverse):
    x = torch.as_tensor(stream(f257,'report')[:max(LENGTHS)].astype('i8'),device='cuda')[None]
    rot = model.rot
    timing = {}
    try:
        for n in LENGTHS:
            model.rot = rotations(n,x.device)
            batch = x[:,:n]
            functions = dict(Dense=lambda:model.hidden(model.table(batch)),
                             Fused=lambda:fast.hidden(model,batch,pools))
            if n==1024:
                functions['Reference'] = lambda:reference(model,batch,pools)
                final_states = model.table(batch)
                functions['Head'] = lambda:model.read(final_states)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
                for op in functions.values():
                    assert torch.isfinite(op()).all()
                torch.cuda.synchronize()
                timing[str(n)] = play(functions,reverse)
            print(n,summarize(timing)[str(n)],flush=True)
    finally:
        model.rot = rot
    return timing

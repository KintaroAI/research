"""F585. Replay F579 with real call admission and freshly produced local evidence."""
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from recsa_permute_data import inputs,blocks
from recsa_echo_index import compile_cpp
from recsa_protected import load_data
from recsa_stream_bench import gpu
from recsa_mining import save
from subword_common import vector,digest,write,load,observations
import recsa_changeclock_path as path
import recsa_changeclock_data as data

eq = np.testing.assert_array_equal


def causality(r,fit):
    other = dict(r)
    for k in ('Local','Local32','Local96','Local512','V96','V512'):
        v = other[k] = r[k].copy()
        if k.startswith('V'):
            v.reshape(-1,4,32)[:,3] += 99.
        else:
            v.reshape(-1,512)[:,256:] += 77.
    for k in path.ARMS:
        eq(path.alarm(k,r,fit)[:,:9],path.alarm(k,other,fit)[:,:9])


def measure(lm,loc,lib,x,fit,ref,pilot,live,uuid):
    if live:
        assert gpu()==uuid
    tree,hashes,seconds = path.build(loc,x)
    eq(hashes,ref['key_hash'].ravel())
    log = dict(build=seconds,rounds=[])
    raw = dict(key_hash=hashes)
    max_error = 0.
    for j in range(-1,8 if live else 0):
        if live:
            assert gpu()==uuid
        r,common = path.common(lib,lm,x)
        max_error = max(max_error,data.check_common(ref,r))
        if j<0:
            raw.update(r)
            causality(r,fit)
        i = max(0,j)%4
        order = path.ARMS[i:]+path.ARMS[:i]
        clock = dict(common=common,order=list(order))
        for k in order:
            z,elapsed = path.execute(lm,loc,lib,x,tree,r,fit,k)
            max_error = max(max_error,data.check(k,z,ref))
            if j<0:
                raw.update({k+'_'+name:v for name,v in z.items()})
                if pilot:
                    empty = z['capacity'][0]==0
                    assert (k=='Never')==empty and np.isfinite(z['cost']).all()
            else:
                clock[k] = dict(seconds=elapsed,capacity=z['capacity'].tolist(),trace=data.trace(z))
        if live:
            assert gpu()==uuid
        if j>=0:
            log['rounds'].append(clock)
            print('Round',j,flush=True)
    return raw,max_error,log


@torch.no_grad()
def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    pilot,verify = mode=='preflight',mode=='verify'
    live = mode=='run'
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    lm,loc,panel,_,cfg = load_data(root/'exp_00558/001_protected',root)
    models = [vector(m) for m in (lm,loc)]
    text = inputs(root,cfg)
    paths = data.bind(root,cfg)
    ix = data.sample()
    cfg.update(ix=ix.tolist(),compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip())
    lib = compile_cpp()
    fit = dict(np.load(paths[1]/'fit.npz'))
    stream,_ = blocks(text)
    gate = out/'setup.json'
    if pilot:
        import test_recsa_changeclock
        test_recsa_changeclock.tests()
        ix = ix[:32]
    else:
        approved = load(gate)
        assert all(approved[k]==v for k,v in cfg.items())
        assert all(v['value']==0 for v in approved['observations'])
    log = dict(uuid=gpu() if live else None,timing={})
    report = dict(files={},errors={},capacity={})
    for t in path.TAGS:
        ref = data.anchors(paths,t,ix)
        raw,err,clock = measure(lm,loc,lib,stream[t][ix],fit,ref,pilot,live,log['uuid'])
        print('Checked',t,len(ix),err,flush=True)
        report['errors'][t] = err
        report['capacity'][t] = {k:raw[k+'_capacity'].tolist() for k in path.ARMS}
        if not pilot:
            report['files'][t] = save(out/(t+'.npz'),raw,verify)
        log['timing'][t] = clock
    for m,v in zip((lm,loc),models,strict=True):
        assert torch.equal(vector(m),v)
    if pilot:
        cfg['pilot'] = report
        cfg['observations'] = observations(data.SPEC,dict(archives=(0,2),rows=(0,len(cfg['ix'])),
            local=(0,64),remote=(0,64),future=(0,2),timing=(0,3)))
        write(gate,cfg)
        return
    trace = out/'timings.json'
    if live:
        write(trace,log)
    report.update(timing=digest(trace),setup=digest(gate),**data.summarize(load(trace)))
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)
    print('Detect and Peak',report['decision'],report['peak'])


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))

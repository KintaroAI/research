"""F562. Compare the same sequence under full and bounded weight refresh."""
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

import recsa_fastpost_index as fixed
import recsa_livepost_index as live
import recsa_livepost_data as data
import recsa_livepost_bench as bench
from rare_index import events
from recsa_utility import save
from subword_common import digest,fingerprint,load,write,observations

eq=np.testing.assert_array_equal


def confirm(libs,x,q,flags):
    py=fixed.Posting(x[:0],flags)
    stores={k:live.new(libs,k,x,flags) for k in live.MODES}
    initial=bench.storage(stores['Query'])
    assert initial['weights']==16*49153 and initial['links']==0
    proof=[]
    index=0
    for end in (1024,49152):
        start=end-16
        for store in stores.values():
            store.grow(start)
        for n in range(start+1,end+1):
            fixed.growing(py,x,n)
            probe=q[index:index+1]
            ref=py.batch(probe)
            expected=sum(t in py.df for t in events(probe[0],flags))
            for m,store in stores.items():
                count=store.grow(n)
                rows=store.query(probe)
                fixed.check(rows,ref)
                if m!='Original':
                    assert count==(n if m=='Eager' else 0)
                    assert rows['calls'][0]==(0 if m=='Eager' else expected)
            proof.append(fingerprint(ref['scores']))
            index+=1
    for store in stores.values():
        fixed.equivalent(store,py)
    return proof


def qualify(cfg,paths,libs):
    from test_recsa_livepost import checks
    checks(libs)
    cfg['proof']={}
    for tag,(x,q,flags,_) in data.banks(paths):
        cfg['proof'][tag]=confirm(libs,x,q,flags)
        print('Python and three native paths agree over 32 changing prefixes',tag,flush=True)
    cfg['observations']=observations(data.SPEC,dict(archives=(0,len(cfg['archives'])),panels=(0,4),
        exact=(0,128),insert=(0,4),damage=(0,1),counts=(0,4),timing=(0,6)))


def stream(libs,x,q,flags,reference):
    store=live.new(libs,'Query',x,flags)
    initial=bench.storage(store)
    ins=np.empty(len(x),'i8')
    ask=np.empty(len(q),'i8')
    outputs=[]
    writes=0
    for n in range(1,len(x)+1):
        before=perf_counter_ns()
        count=store.grow(n)
        ins[n-1]=perf_counter_ns()-before
        writes+=count
        if n%16==0:
            i=len(outputs)
            item=q[i:i+1]
            before=perf_counter_ns()
            found=store.query(item)
            ask[i]=perf_counter_ns()-before
            outputs.append(found)
    assert (ins>0).all() and (ask>0).all()
    trace=bench.combine(outputs)
    assert np.all(trace['pool']<16*(1+np.arange(len(q)))[:,None])
    cold=fixed.build(libs[0],x,flags,len(x))
    entries=store.snapshot()
    rebuilt=cold.snapshot()
    eq(entries,rebuilt)
    final=store.query(q)
    fixed.check(final,reference)
    fixed.check(final,cold.query(q))
    meta=dict(first=initial,final=bench.storage(store),cold=bench.storage(cold),
              insert_calls=writes,max_calls=int(trace['calls'].max()),
              query_calls=int(trace['calls'].sum()),snapshot=fingerprint(entries[np.argsort(entries[:,0])]))
    return trace,meta,dict(insert=ins.tolist(),query=ask.tolist())


def collect(bank,libs,verify):
    x,q,flags,reference=bank
    trace,info,arrivals=stream(libs,*bank)
    windows=[]
    logs={}
    for i,n in enumerate(bench.STOPS):
        sample=q[i*bench.WINDOW:(i+1)*bench.WINDOW]
        rows,logs[str(n)]=bench.window(libs,x,flags,sample,n,verify)
        windows.append(rows)
    trace.update({'window_'+k:v for k,v in bench.combine(windows).items()})
    return trace,info,arrivals,logs


def study(out,paths,libs,verify):
    raw,streams={},{}
    logpath=out/'timings.json'
    log=load(logpath) if verify else dict(arrivals={},windows={})
    for tag,bank in data.banks(paths):
        trace,streams[tag],arrival,rows=collect(bank,libs,verify)
        raw[tag]=save(out/(tag+'.npz'),trace,verify)
        if verify:
            for k,v in rows.items():
                assert v['marks']==log['windows'][tag][k]['marks']
        else:
            log['arrivals'][tag]=arrival
            log['windows'][tag]=rows
        print('Matched streamed arrivals, cold records, windows and query costs',tag,flush=True)
    if not verify:
        write(logpath,log)
    results=bench.summary(log['windows'])
    return dict(raw=raw,streams=streams,time_sha=digest(logpath),results=results,
                **bench.verdict(results,streams))


def main(mode,out,root):
    torch.set_num_threads(1)
    cfg,paths=data.bind(root)
    libs,cfg['compiled']=live.compile_modules()
    out.mkdir(parents=True,exist_ok=True)
    gate=out/'setup.json'
    if mode=='preflight':
        qualify(cfg,paths,libs)
        write(gate,cfg)
        return
    approved=load(gate)
    assert all(approved[k]==v for k,v in cfg.items())
    assert all(z['value']==0 for z in approved['observations'])
    verify=mode=='verify'
    result=study(out,paths,libs,verify)
    result.update(setup=digest(gate))
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F562',result['decision'],result['speed'],result['space'],result['counts'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))

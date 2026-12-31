"""F578. CPU-only native pair lookup at matched F571 visits."""
import os
from pathlib import Path
import sys

import numpy as np

import recsa_pairstop_data as data
import recsa_pairstop_index as native
import recsa_pairstop_stats as stats
from recsa_streamrank import protected
from subword_common import load,write,digest,observations


def host():
    ids = sorted(os.sched_getaffinity(0))
    which = ids[-1]
    model = Path('/proc/cpuinfo').read_text().split('model name',1)[1].splitlines()[0].strip()
    return dict(cpu=which,model=model,affinity=len(ids))


def conduct(lib,out,verify,release,paths,panel,net,df,letters,pilot,cpu):
    if pilot:
        from test_recsa_pairstop import tests
        tests(lib)
    else:
        clock = out/'timings.npz'
        timings = np.load(clock)['ns'] if verify else np.zeros((2,8,4,2),'i8')
    groups,counts,extra,storage = [],[],[],[]
    rotation = hits = 0
    indices = np.r_[0:32,3072:3104] if pilot else np.arange(6144)
    weights = np.log(65537/(1+df.astype('f8')))
    for b in (0,1):
        rows,q,tags,record,z,tree = data.bank(paths,panel,b,df,letters,indices)
        tables,space = native.make(record)
        storage.append(space)
        assert sum(space[0].values())==release['work']['extra'][b]['dictionary']
        cap = z['Half_work'][:,2]//2
        calls = {name:native.arguments(lib,tables,name,tags,cap,weights) for name in native.NAMES}
        values = {k:tuple(x.copy() for x in call()) for k,call in calls.items()}
        data.checked(values,z)
        original = values['Original'][0]
        if pilot:
            wrong,_ = native.arguments(lib,tables,'Both',np.roll(tags,len(q)//2,axis=0),cap,weights)()
            rotation += int(np.any(wrong!=original,axis=1).sum())
        elif not verify:
            timings[b] = stats.measure(calls,values,cpu)
        replay = data.finish(rows,q,tree,original,z,b,letters,net)
        label = panel['truth'][b,indices]
        hits += int((label[:,None]==replay['selected']).any(1).sum())
        groups.append(original)
        counts.append({k:v[1] for k,v in values.items()})
        extra.append(replay)
        print('Identical ordered visits, finalists and choices',b,len(q),flush=True)
    if pilot:
        assert rotation>0
        return rotation
    assert hits==release['metrics']['pooled']['table']['Half']['two']
    if not verify:
        with clock.open('xb') as f:
            np.savez(f,ns=timings)
    raw = {k:np.stack([s[k] for s in counts]) for k in native.NAMES}
    trace = dict(**raw,visits=np.stack(groups),**{k:np.stack([t[k] for t in extra]) for k in extra[0]})
    sha = protected(out/'lookup.npz',trace,verify)
    report = stats.summarize(raw,storage,timings)
    print('Space, comparisons, logical bytes',report['size'],report['probes'],report['traffic'],flush=True)
    return dict(raw=sha,timings=digest(clock),hits=hits,**report)


def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    setup,paths,panel,net,df,letters,release = data.bind(root)
    lib,build = native.compile_module()
    setup.update(compiler=build,host=host())
    out.mkdir(exist_ok=True,parents=True)
    file = out/'setup.json'
    inputs = release,paths,panel,net,df,letters
    if mode=='preflight':
        changed = conduct(lib,out,False,*inputs,True,setup['host']['cpu'])
        setup['rotated'] = changed
        setup['observations'] = observations(data.SPEC,dict(archives=(0,len(paths)),
            separate=(0,len(panel['truth'][0])),anchors=(0,128),rotated=(0,changed),
            coverage=(0,8),decision=(0,6)))
        write(file,setup)
        return
    fixed = load(file)
    assert all(fixed[k]==v for k,v in setup.items())
    assert all(k['value']==0 for k in fixed['observations'])
    verify = mode=='verify'
    results = conduct(lib,out,verify,*inputs,False,fixed['host']['cpu'])
    results['setup'] = digest(file)
    if verify:
        assert results==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),results)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))

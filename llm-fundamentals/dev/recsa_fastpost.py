"""F550. Compare complete ordered candidates, incremental writes and live forecasts."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

import recsa_fastpost_data as data
import recsa_fastpost_index as index
import recsa_fastpost_time as timing
import recsa_stream_read as old
from recsa_utility import save
from subword_common import digest,fingerprint,load,observations,write

STOPS = (24576,36864,49152)
eq = np.testing.assert_array_equal


def compare(a,ix,routes,n):
    pool,scores,work = (routes[k] for k in ('pool','scores','work'))
    q = a['q'][ix]
    selected = timing.candidates(a['x'][:n],q,a['key'][:n],a['v'][ix],pool)
    if n==49152:
        for k,v in a['known'].items():
            eq(routes[k][:,:v.shape[1]],v[ix])
        ids = a['final'][ix]
        eq(selected[0],ids)
        eq(selected[1],a['x'][ids])
        eq(selected[2],old.cosine(a['key'][ids],a['v'][ix]))
    assert (pool[:,:16]>=0).all() and pool.max()<n
    assert (work[:,2]<=256).all() and np.isfinite(scores).all()
    return dict(ids=fingerprint(selected[0]),score=fingerprint(scores),work=fingerprint(work),
                pool=fingerprint(pool),record=fingerprint(selected[1]),cosine=fingerprint(selected[2]))


def qualify(cfg,lib,models,panels):
    from test_recsa_fastpost import synthetic
    synthetic(lib)
    letters = models[1].letters.cpu().numpy()
    proof = {}
    for name,rows in panels.items():
        for b,a in enumerate(rows):
            tag = name+str(b)
            x,ix = a['x'],a['sample'][:32]
            native = index.Native(lib,x,letters)
            py = index.Posting(x[:0],letters)
            marks = proof[tag] = []
            for n in STOPS:
                index.growing(py,x,n)
                native.grow(n)
                ref = py.batch(a['q'][ix])
                index.check(native.query(a['q'][ix]),ref)
                marks.append(compare(a,ix,ref,n))
                assert py.df and len(py.df) == native.space()['keys']
            index.equivalent(native,py)
            timing.live(a,'PythonShared',models,ix,py.batch)
            for k in ('NativeShared','NativeThree','NativePointer'):
                timing.live(a,k,models,ix,native.query)
            print('Qualified three prefixes and all readers',tag,flush=True)
    cfg['proof'] = proof
    cfg['observations'] = observations(data.SPEC,dict(archives=(0,len(cfg['archives'])),
        panels=(0,4),exact=(0,128),growth=(0,12),reads=(0,128),arithmetic=(0,5),timing=(0,4)))


def pair(py,native):
    left,right = index.python_space(py),native.space()
    for k in ('rows','keys','links'):
        assert left[k]==right[k]
    return dict(python=left,native=right)


def cold_growth(lib,a,letters):
    x = a['x']
    py,first = index.timed(index.Posting,x,letters)
    native,second = index.timed(index.build,lib,x,letters,len(x))
    cold = dict(py_time=first,native_time=second,**pair(py,native))
    doc = index.equivalent(native,py)
    cold['snapshot'] = fingerprint(doc)
    # Construction of the empty growing index is charged to the first write.
    before = perf_counter()
    py_growth = index.Posting(x[:0],letters)
    py_open = perf_counter()-before
    growing,native_open = index.timed(index.Native,lib,x,letters)
    logs = []
    ix = a['sample']
    for n in STOPS:
        _,dt = index.timed(index.growing,py_growth,x,n)
        _,ct = index.timed(growing.grow,n)
        ref = py_growth.batch(a['q'][ix])
        index.check(growing.query(a['q'][ix]),ref)
        mark = compare(a,ix,ref,n)
        stats = pair(py_growth,growing)
        logs.append(dict(py_time=dt+py_open,native_time=ct+native_open,
                         mark=mark,**stats))
        py_open = native_open = 0.
    summary = index.equivalent(growing,py_growth)
    eq(summary,doc)
    assert py_growth.df==py.df and py_growth.posting==py.posting
    logs[-1]['snapshot'] = fingerprint(summary)
    return (py,native),dict(cold=cold,growth=logs)


def validate(lib,tag,bank,writer,verify,ref,out):
    letters = writer.letters.cpu().numpy()
    x,q = bank['x'],bank['q']
    torch.cuda.synchronize()
    t = perf_counter()
    key = old.combine(old.encode(writer,x[:,64:]),old.encode(writer,x[:,:64]))
    torch.cuda.synchronize()
    dt = perf_counter()-t
    eq(key,bank['key'])
    eq(old.encode(writer,q),bank['v'])
    (py,native),record = cold_growth(lib,bank,letters)
    record.update(keytime=dt,keys=key.nbytes,text=x.nbytes)
    if tag.startswith('478'):
        # All 256 columns, all ranked scores and all work counters were retained by F478.
        reference = bank['known']
    elif verify:
        # The reference below is the exact Python output saved in this run.
        reference = data.prior.arrays(out/(tag+'.npz'))
    else:
        reference = py.batch(q)
    current = native.query(q)
    index.check(reference,current)
    record['mark'] = compare(bank,slice(None),current,len(x))
    if verify:
        assert record['mark'] == ref['mark']
        assert record['cold']['snapshot'] == ref['cold']['snapshot']
        for a,b in zip(record['growth'],ref['growth'],strict=True):
            assert a['mark'] == b['mark']
    print('Full list, scores, work, keys and inputs matched',tag,flush=True)
    return record,(py,native),save(out/(tag+'.npz'),current,verify)


def study(out,lib,models,panels,verify):
    logpath = out/'timings.json'
    old_log = load(logpath) if verify else None
    records,indices,raw = {},{},{}
    for name,rows in panels.items():
        for b,a in enumerate(rows):
            tag = name+str(b)
            ref = old_log['writes'][tag] if verify else None
            row,stores,h = validate(lib,tag,a,models[1],verify,ref,out)
            records[tag],indices[name,b],raw[tag] = row,stores,h
    if not verify:
        live = timing.measure(panels,indices,models)
        write(logpath,dict(writes=records,**live))
    complete = load(logpath)
    summary = timing.summarize(complete)
    return dict(raw=raw,time_sha=digest(logpath),results=summary,
                **timing.verdict(summary,complete['writes']))


@torch.no_grad()
def main(mode,out,root):
    cfg,models,panels = data.setup(root)
    lib,cfg['compiled'] = index.compile_module()
    out.mkdir(parents=True,exist_ok=True)
    setup = out/'setup.json'
    if mode=='preflight':
        qualify(cfg,lib,models,panels)
        assert data.prior.old.frozen(models)==cfg['frozen']
        write(setup,cfg)
        return
    spec = load(setup)
    assert all(spec[k]==v for k,v in cfg.items()) and all(i['value']==0 for i in spec['observations'])
    result = study(out,lib,models,panels,mode=='verify')
    result['setup'] = digest(setup)
    assert data.prior.old.frozen(models)==cfg['frozen']
    if mode=='verify':
        assert result == load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),result)
    print('F550',result['decision'],result['timing_pass'],result['space_pass'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))

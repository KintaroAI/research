"""F676. Isolate overlap higher in the tree, then compose it with text overlap."""
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from . import boundaries, features, pair_record as pairs, panel, pointer, record, stress, windows
from .common import configure, dump, gate, sha

ORDER = ('forward','reverse','repeat')


def data(prior,base):
    tok = base/'exp_00257/001_corpus'
    x,t,truth,gold,w = windows.inputs(prior,base)
    with np.load(prior/'confirm64.npz') as f:
        y = f['y'][f['pos']==3]
    linked = np.stack([y[:,2],y[:,1],(y[:,0]+1)%len(panel.NAMES)],1)
    assert (linked[:,0] != linked[:,2]).all() and (linked[:,2] != y[:,0]).all()
    a,o,b = pointer.literal(linked,pointer.dictionaries(tok,panel.NAMES)).T
    u = (t+3)%8
    other = panel._render(panel.TEMPLATES,u,w,a=a,o=o,b=b)
    assert np.array_equal(panel.parse(other,tok),linked)
    slots = np.array([(1,4,6),(6,4,1)]*3+[(1,5,3),(6,4,0)])[u]
    assert np.array_equal(np.take_along_axis(other,slots,1),np.stack([a,o,b],1))
    old = stress._two(x,y,t,tok)['dual']['x']
    keep = y[:,1] == 0
    assert keep.sum()==1280 and (np.bincount(t[keep])==160).all()
    return dict(first=x[:,24:32], second=other, source=truth-24, target=slots,
                filler=x.reshape(-1,8,8)[:,[0,1,2,4,6,7]], keep=keep, old=old)


def arrange(data,stream,start,small=False):
    take = data['keep'] if small else slice(None)
    first,second = (data[k][take] for k in ('first','second'))
    a,b = (data[k][take] for k in ('source','target'))
    if stream=='reverse':
        first,second,a,b = second,first,b,a
    elif stream=='repeat':
        second,b = first,a
    else:
        assert stream=='forward'
    x = np.empty((len(a),8,8),dtype='i2')
    x[:,start],x[:,start+2] = first,second
    x[:,np.setdiff1d(np.arange(8),[start,start+2])] = data['filler'][take]
    truth = np.stack([8*start+a,8*(start+2)+b],1)
    return x.reshape(-1,64),truth


def blocks(x,step):
    return windows.windows(x)[:,::step]


def extract(x,step,cache):
    ids,wire,at,_ = cache
    v = blocks(x,step)
    ix = boundaries.positions(v.reshape(-1,8),ids).reshape(v.shape[:2])
    assert np.array_equal(ids[ix],v)
    return wire[ix],(at[ix]+np.arange(0,57,step)[None,:,None]).astype('u1')


def preflight(prior,base,e5,out,spec):
    out.mkdir(exist_ok=False,parents=True)
    cfg = configure(676)
    src = data(prior,base)
    obs = [('chain','verified',10240,1), ('stress','forms',1280,1)]
    p = np.arange(6)
    score = np.zeros((6,8),dtype='f4')
    score[p,p],score[p,p+2] = 3,2
    known = pairs.local(score)
    for i,key in enumerate(pairs.LOCAL):
        success = (known[:,i] == np.stack([p,p+2],axis=1)).all(1)
        obs.append(('coverage',key,6,success.sum()))
    score[p,p+2] = -1
    damaged = pairs.local(score)
    for key,selected in [('both',known),('damaged',damaged)]:
        obs.append(('fixture',key,6,(selected[:,2] == np.stack([p,p+2],1)).all(1).mean()))
    x = src['old']
    tok = base/'exp_00257/001_corpus'
    pilot = [blocks(arrange(src,tag,3,True)[0][:256],2).reshape(-1,8) for tag in ORDER]
    ids = features.distinct([x,*pilot])
    cache = ids,*record.encode(prior,base,e5,ids)
    wire,at = extract(x,8,cache)
    top = pairs.local(record.strength(wire))[:,-1]
    ix = np.arange(len(x))[:,None]
    lex = pointer.dictionaries(tok,panel.NAMES)
    truth = np.stack([pointer.literal(panel.parse(x[:,k:k+8],tok),lex) for k in [24,40]],1)
    actual = pointer.unpack(wire[ix,np.sort(top,1)])[0]
    obs.append(('old','both',len(x),(actual==truth).all((1,2)).sum()))
    # Two windows reading one occurrence, plus the same words sixteen
    # places later. Mark the earlier occurrence with a stronger score.
    pos = 2*np.arange(29)[None,:,None]+np.arange(3)[None,None,:]
    pos[:,4] = pos[:,5]
    ids = np.arange(87).reshape(1,29,3)
    ids[:,[5,12]] = ids[:,4:5]
    pos[:,12] = pos[:,4]+16
    s = np.ones_like(ids,dtype='f4')
    s[:,4],s[:,5],s[:,12] = 10,9,8
    test = pairs.recursive(pointer.pack(ids,s),pos)[0,2]
    assert test.tolist() == [[4,4],[4,5],[4,0],[4,12]]
    obs.append(('recursive','keys',4,1))
    dump(out/'config.json',dict(device=cfg,features=cache[-1]))
    gate(out,spec,obs)


def score(at, truth, winner):
    # Attribute predictions only after all parent decisions. Reporting order
    # is chronological, with the unmodified rank also saved for auditing.
    row = np.arange(len(at))
    choices = np.sort(winner,axis=1)
    pred = at[row[:,None],choices]
    correct = (pred == truth).all(2)
    alias = (pred[:,0]==pred[:,1]).all(1)
    return correct.all(1), dict(first=int(correct[:,0].sum()), second=int(correct[:,1].sum()),
        both=int(correct.all(1).sum()), same_window=int((choices[:,0]==choices[:,1]).sum()),
        same_source=int(alias.sum()))


def append(counts,metrics):
    for k,v in metrics.items():
        counts.setdefault(k,[]).append(v)


def save(file,rows,audit):
    packed = {k:np.stack([np.stack([r[k] for r in chunk]) for chunk in rows]) for k in rows[0][0]}
    if audit:
        with np.load(file) as f:
            for k,v in packed.items():
                assert np.array_equal(v,f[k]), (file,k)
    else:
        np.savez(file,**packed)


def local(src,cache,out,audit):
    result,rows = {}, []
    for stream in ORDER[:2]:
        result[stream] = methods = {k:{} for k in (*pairs.LOCAL,'flat')}
        chunks = []
        for j in range(6):
            x,truth = arrange(src,stream,j)
            wire,at = extract(x,8,cache)
            winner = pairs.local(record.strength(wire)).astype('u1')
            chunks.append(dict(x=x,truth=truth.astype('u1'),wire=wire,at=at,winner=winner))
            hits = {}
            good = (at[:,[j,j+2]]==truth).all((1,2))
            for i,k in enumerate(methods):
                hits[k],metrics = score(at,truth,winner[:,i])
                eligible = k=='flat' or any(a<=j and j+2<a+4 for a in pairs.LOCAL[k])
                assert (hits[k] <= (good & eligible)).all()
                append(methods[k],dict(metrics,available=int(good.sum())*int(eligible)))
            for k in ('disjoint','matched','flat'):
                append(methods['overlap'],{f'gained_{k}':int((hits['overlap']&~hits[k]).sum()),
                                           f'lost_{k}':int((~hits['overlap']&hits[k]).sum())})
        rows.append(chunks)
        h = {k:sum(m['both']) for k,m in methods.items()}
        print(stream,'exact local pairs',h)
    save(out/'local.npz',rows,audit)
    return result


def recursive(src,cache,out,audit):
    result,rows = {}, []
    for stream in ORDER:
        result[stream] = report = {k:{r:{} for r in pairs.RULES} for k in pairs.PARENTS}
        chunks = []
        base,ref = arrange(src,stream,3,True)
        for shift in range(8):
            x,truth = np.roll(base,-shift,axis=1),ref-shift
            wire,at = extract(x,2,cache)
            winner = pairs.recursive(wire,at).astype('u1')
            chunks.append(dict(x=x,truth=truth.astype('u1'),wire=wire,at=at,winner=winner))
            # The two events are separated by a whole neutral block, so
            # a leaf that includes one cannot contain the other.
            available = (at[:,:,None,:]==truth[:,None,:,:]).all(3).any(1).all(1)
            for i,k in enumerate(pairs.PARENTS):
                for j,r in enumerate(pairs.RULES):
                    chosen = winner[:,i,j]
                    hits,counts = score(at,truth,chosen)
                    assert (hits<=available).all()
                    diff = (chosen!=winner[:,0,j]).any(1)
                    append(report[k][r], dict(counts, available=int(available.sum()),
                                              different=int(diff.sum())))
        rows.append(chunks)
        for arm,values in report.items():
            print(stream,arm,'exact across shifts',{r:sum(m['both']) for r,m in values.items()})
    save(out/'recursive.npz',rows,audit)
    return result


def evaluate(prior,base,e5,out,audit):
    configure(676)
    start = perf_counter()
    src = data(prior,base)
    pool = [src['first'],src['second'],src['filler'].reshape(-1,8)]
    for stream in ORDER:
        x,_ = arrange(src,stream,3,True)
        pool.append(windows.panel_windows(x).reshape(-1,8))
    ids = features.distinct(pool)
    cache = ids,*record.encode(prior,base,e5,ids)
    seconds = perf_counter()-start
    print('distinct',len(ids),'encoding seconds',seconds)
    a = local(src,cache,out,audit)
    b = recursive(src,cache,out,audit)
    results = dict(local=a,recursive=b,features=cache[-1],size=len(ids))
    if audit:
        assert results == json.loads((out/'results.json').read_text())
    else:
        dump(out/'results.json',results)
        dump(out/'timing.json',dict(encode_seconds=seconds, total_seconds=perf_counter()-start))


def run(cmd,prior,base,e5,out,spec):
    if cmd=='check':
        return preflight(prior,base,e5,out,spec)
    assert sha(spec)==json.loads((out/'qualification.json').read_text())['spec_sha256']
    assert cmd in ('fit','audit')
    evaluate(prior,base,e5,out,cmd=='audit')


if __name__=='__main__':
    run(sys.argv[1],*map(Path,sys.argv[2:]))

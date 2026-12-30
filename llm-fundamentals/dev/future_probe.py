"""F273. Natural continuation pairs, time prediction checks and fixed search panels."""
from pathlib import Path
import numpy as np

from audit257 import load
from audit259 import _rank
import natural_gallery as natural
import subword_events as events
import subword_gallery as synthetic
from subword_return import sha, values

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00261-subword-future.json'
ARMS = ('Future','Shift')
SEED = 2731
BATCH = 256
CHECKS = (0,512,2048,8192,16384)
COUNTS = dict(train=CHECKS[-1]*BATCH,validation=1024,report=8192)


def signature(rows):
    assert rows.ndim == 2 and rows.dtype == np.dtype('<u2') and rows.shape[1] == 16
    return np.ascontiguousarray(rows).view('V32').ravel()


def locations(source, forbidden, n, seed, earlier=()):
    """Take one random start per permuted block. Each block supplies at most one row."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(source)//32).astype('i4')
    order = 32*order + rng.integers(17,size=len(order),dtype='i4')
    kept, left = [],n
    for chunk in range(0,len(order),262144):
        pos = order[chunk:chunk+262144]
        rows = source[pos[:,None]+np.arange(16)]
        ok = ~forbidden[rows].any(axis=1)
        if earlier:
            # Only held splits use this path. Check all unique 16-ID strings
            # against training, without making training depend on either split.
            assert chunk == 0 and len(order) <= 262144
            keys = signature(rows)
            for old in earlier:
                indices = np.searchsorted(old,keys)
                ok &= old[np.minimum(indices,len(old)-1)] != keys
            _,first = np.unique(keys,return_index=True)
            ok &= np.isin(np.arange(len(keys)),first)
        take = pos[ok][:left]
        kept.append(take)
        left -= len(take)
        if left == 0:
            break
    assert not left
    starts = np.concatenate(kept)
    assert len(np.unique(starts//32)) == n and np.max(starts%32) <= 16
    ids = source[starts[:,None]+np.arange(16)]
    assert not forbidden[ids].any()
    return starts,ids


def schedule(f257, counts=COUNTS):
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    bad = np.array([b'\n' in p or b'\r' in p for p in pieces])
    assert len(bad) == 10000
    earlier = []
    order, data, meta = {},{},{}
    for i,(name,n) in enumerate(counts.items()):
        source = np.memmap(f257/(name+'.bin'),mode='r',dtype='<u2')
        pos,ids = locations(source,bad,n,SEED+i,earlier)
        order[name],data[name] = pos,ids
        meta[name] = dict(n=n,starts=sha(pos),ids=sha(ids))
        earlier.append(np.sort(signature(ids)))
    return order,data,meta


def fourway(pred, target):
    """Return fractional votes for the true successor and its per-row MSE."""
    assert pred.shape == target.shape and len(pred)%4 == 0
    x,y = [a.astype('f8').reshape(len(a)//4,4,-1) for a in (pred,target)]
    sq_x = (x*x).sum(2)[:,:,None]
    sq_y = (y*y).sum(2)[:,None,:]
    distance = (sq_x+sq_y-2*(x @ y.transpose(0,2,1)))/x.shape[-1]
    w = synthetic.vote(-distance.reshape(-1,4)).reshape(distance.shape)
    correct = np.diagonal(w,axis1=1,axis2=2).ravel()
    tie = (w.max(2) < 1).ravel()
    error = np.square(x-y).mean(axis=2).ravel()
    return correct,error,tie


def qualify():
    truth = np.tile(np.eye(4),(2,1))
    out = {}
    for label,x in [('oracle',truth),('constant',np.ones_like(truth)),('wrong',np.roll(truth,1,0))]:
        hits,_,ties = fourway(x,truth)
        out[label] = float(hits.mean())
        assert (ties == (label=='constant')).all()
    assert out == dict(oracle=1.,constant=.25,wrong=0.)
    return out


def history(key, target):
    hits, err, _ = fourway(values(key),values(target))
    return dict(accuracy=float(hits.mean()),mse=float(err.mean()),keys=sha(key))


def intervals(columns):
    """Paired bootstrap over complete four-way groups. Bound peak memory per draw."""
    names = list(columns)
    rows = np.column_stack(list(columns.values())).reshape(-1,4,len(names)).mean(1)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(100):
        picks = rng.integers(len(rows),size=(50,len(rows)))
        boot.append(rows[picks].mean(1))
    bounds = np.quantile(np.concatenate(boot),[.025,.975],axis=0).T
    return {k:dict(estimate=float(value),ci95=ci.tolist())
            for k,value,ci in zip(names,rows.mean(0),bounds,strict=True)}


def diagnostics(wire):
    x = values(wire).reshape(len(wire),512).astype('f8')
    _,counts = np.unique(np.ascontiguousarray(wire).view('V1024'),return_counts=True)
    return dict(n=len(x),distinct=len(counts),top=float(counts.max()/len(x)),
                rank=_rank(x),variance=float(x.var(0).sum()),
                slot_rank=[_rank(slot) for slot in np.split(x,2,axis=1)])


def temporal(keys, target, mean, ids):
    """Only the time diagnostic compares keys to observed future messages."""
    truth = values(target)
    separate = ~(ids[:,:8,None] == ids[:,None,8:]).any(axis=(1,2))
    assert separate.any()
    zero = np.broadcast_to(mean,truth.shape)
    inputs = {k:values(v) for k,v in keys.items()}
    inputs.update(Mean=zero,Unit=zero/np.linalg.norm(mean,axis=1,keepdims=True))
    top, errors, scores = {},{},{}
    for name,pred in inputs.items():
        hit,err,tie = fourway(pred,truth)
        top[name],errors[name] = hit,err
        scores[name] = dict(mse=float(err.mean()),accuracy=float(hit.mean()),
                            strict=int((hit==1).sum()),ties=int(tie.sum()),
                            disjoint=float(hit[separate].mean()))
    assert abs(top['Unit'].mean()-.25) < 1e-12
    change = intervals(dict(accuracy=top['Future'],
                            vs_shift=top['Future']-top['Shift'],
                            vs_copy=top['Future']-top['Raw'],
                            mse_vs_shift=errors['Shift']-errors['Future'],
                            mse_vs_mean=errors['Mean']-errors['Future'],
                            mse_vs_unit=errors['Unit']-errors['Future']))
    return dict(arms=scores,disjoint=int(separate.sum()),n=len(ids),intervals=change)


def artificial(panel, z, decoded):
    sim = synthetic.cosine(z)
    marks = panel.parse(decoded)
    both = np.where((marks>=0).all(axis=1),4*marks[:,0]+marks[:,1],-1)
    tags = dict(animal=marks[:,0], action=marks[:,1], joint=both)
    output = {}
    for kind,s in synthetic.searches().items():
        values = sim[s.q[:,None],s.candidates]
        output[kind] = synthetic.score(s,values,tags.get(kind))
        output[kind]['examples'] = synthetic.examples(panel,s,values,decoded)
    return output


def search(key, panels, decoded):
    """Ranking uses current keys. Readouts are always from the actual stored details."""
    center = values(key['text']).mean(axis=0,dtype='f8')
    x = values(key['natural'])-center
    marks = panels['natural'].parse(decoded['natural'])[:,0]
    matched = natural.evaluate(synthetic.cosine(x),panels['pool'],marks)
    controlled = artificial(panels['synthetic'],values(key['synthetic'])-center,decoded['synthetic'])
    h = values(key['roles']).reshape(-1,4,2,2,256)
    roles = events.score(panels['roles'],h,decoded['roles'],center=center)
    return dict(natural=matched,synthetic=controlled,roles=roles,
                spread={k:diagnostics(key[k]) for k in ('report','natural','roles') if k in key},
                intact_spread=diagnostics(key['natural'][:512]))


def paired(arms, archive, panel, balances):
    future = arms['Future']
    out = {}
    for control in ('Raw','Shift'):
        base = arms[control]
        diff = balances['Future']-balances[control]
        roles = events._confidence(panel,diff,5000,260)
        out[control] = dict(natural=natural.paired(future['natural'],base['natural']),
                            synthetic=synthetic.paired(future['synthetic'],base['synthetic']),
                            roles=dict(zip(events.STRATA,roles,strict=True)))
    out['controls'] = {k:natural.paired(future['natural'],v)
                       for k,v in archive['controls'].items()}
    return out


def decision(time, future, paired):
    a = time['intervals']
    u = future['natural']['full']['intact']
    checks = dict(above_chance=a['accuracy']['ci95'][0]>.25,
                  above_shift=a['vs_shift']['ci95'][0]>0,
                  above_unit=a['mse_vs_unit']['ci95'][0]>0)
    transfer = dict(geometry=u['estimate']>=.4 and u['ci95'][0]>.25
                    and min(u['forward'],u['backward'])>.25,
                    joint=u['joint']['gain']['ci95'][0]>0,
                    raw=paired['Raw']['natural']['full']['ci95'][0]>0,
                    shift=paired['Shift']['natural']['full']['ci95'][0]>0)
    return dict(temporal=checks,natural=transfer), (
        'success' if all(checks.values()) and all(transfer.values()) else 'negative')

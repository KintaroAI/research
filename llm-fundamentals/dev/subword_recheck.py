"""F311. Post hoc counts on open, already verified predictions. No model dependencies."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

import recheck_archive as arc
from recheck_archive import ANIMALS, ARMS, BANDS, CODES, SEARCH, digest, load


def bucket(windows):
    """Fast prefilter on an eight-ID anchor. Never accept a match from this index."""
    pairs = windows.view('<u8').reshape(-1,2)
    return ((pairs[:,0]*np.uint64(0x52dce729)+pairs[:,1]*np.uint64(0x38495ab5))>>44)


def corpus_matches(train,queries,freq,chunk=1<<20):
    """Scan train once. Filter on one relatively uncommon eight-ID block per row.
    A hit must match the entire aligned row, including boundaries of scan chunks.
    """
    assert train.dtype==np.dtype('<u2')
    pending = defaultdict(list)
    active = np.zeros(1<<20,dtype=bool)
    seen = set()
    for rows in queries.values():
        width = rows.shape[1]
        assert width%8==0 and rows.dtype==train.dtype
        tiles = rows.reshape(len(rows),width//8,8)
        offset = freq[tiles].sum(-1).argmin(1)
        anchors = tiles[np.arange(len(rows)),offset]
        for row,part,j in zip(rows,anchors,offset,strict=True):
            pending[part.tobytes()].append((row.tobytes(),int(j)*8,width))
    windows = np.lib.stride_tricks.sliding_window_view(train,8)
    for start in range(0,len(windows),chunk):
        if not pending:
            break
        # Drop completed frequent anchors from the prefilter as we scan.
        if start%(8*chunk)==0:
            active.fill(False)
            anchors = np.frombuffer(b''.join(pending),dtype='<u2').reshape(-1,8)
            active[bucket(anchors)] = True
        piece = windows[start:start+chunk]
        for index in np.flatnonzero(active[bucket(piece)]):
            part = piece[index].tobytes()
            if part not in pending:
                continue
            todo = []
            for key,off,width in pending.pop(part):
                i = start+int(index)-off
                if 0<=i<=len(train)-width and train[i:i+width].tobytes()==key:
                    seen.add(key)
                else:
                    todo.append((key,off,width))
            if todo:
                pending[part] = todo
    return {k:np.array([row.tobytes() in seen for row in rows]) for k,rows in queries.items()}


def sampled(train,rows,starts):
    """Find matching text at the actual draws. Different starting offsets may be equal."""
    active = np.zeros(1<<20,dtype=bool)
    active[bucket(rows)] = True
    windows = np.lib.stride_tricks.sliding_window_view(train,8)
    seen = set()
    for offset in range(0,len(starts),500):
        batch = windows[starts[offset:offset+500].ravel()]
        seen.update(map(bytes,batch[active[bucket(batch)]]))
    return np.array([row.tobytes() in seen for row in rows])


def masks(paths,rows,freq):
    train,_ = arc.open_corpus(paths)
    result = corpus_matches(train,rows,freq)
    for n,models in ARMS.items():
        with np.load(paths[n]/(models[0]+'-updates.npz')) as f:
            hits = sampled(train,rows['windows'],f['starts'])
        assert not (hits&~result['windows']).any()
        result['sampled'+str(n)] = hits
    return result


def tally(correct):
    return dict(n=len(correct),tokens=correct.size,correct=int(correct.sum()),
                exact=int(correct.all(-1).sum()))


def phrases(paths,mask):
    result = {}
    for n,models in ARMS.items():
        seen = mask['sampled'+str(n)]
        inside = mask['windows']
        groups = dict(total=np.ones_like(seen),sampled=seen,present_only=inside&~seen,absent=~inside)
        for k in models:
            with np.load(paths[n]/(k+'.npz')) as f:
                ok = f['pred'][0]==f['ids']
            result[k] = {key:tally(ok[pick]) for key,pick in groups.items()}
    return result


def witness(ids,packet):
    """All unordered same-prefix pairs with different second halves, counting multiplicity."""
    n,width = ids.shape
    prefix = ids[:,:width//2]
    left,right = np.split(packet,2,axis=1)
    def same(a,b):
        rows = ((x.tobytes(),y.tobytes()) for x,y in zip(a,b,strict=True))
        return sum(k*(k-1)//2 for k in Counter(rows).values())
    def conditional(wire):
        return same(prefix,wire)-same(ids,wire)
    return dict(pairs=conditional(packet[:,:0]),first=conditional(left),second=conditional(right))


def splice(ids,pred):
    """The donor supplies slot one. The reciprocal swap is the same intervention rotated."""
    assert len(ids)%2==0 and ids.shape[1]%2==0
    shift = len(ids)//2
    def donor(x):
        return np.roll(x,shift,axis=0)
    assert np.array_equal(donor(pred[0]),pred[1]) and np.array_equal(donor(pred[2]),pred[3])
    d = ids.shape[1]//2
    def mixture(x):
        z = np.column_stack((donor(x)[:,:d],x[:,d:]))
        ok = z==pred[2]
        return dict(**tally(ok),halves=[int(ok[:,:d].sum()),int(ok[:,d:].sum())])
    return dict(intact=tally(pred[0]==ids),original=mixture(ids),decoded=mixture(pred[0]))


def swaps(paths):
    records,foils = {},{}
    for n,k,d in ((263,'Mean',3),(263,'Vector',3),(279,'Trained',5)):
        with np.load(paths[n]/(k+'.npz')) as f:
            ids = f['ids']
            records[k] = splice(ids,f['pred'][d])
            if n==263:
                foils[k] = {str(8<<i):witness(ids.reshape(-1,8<<i),f['wire'+str(i)]) for i in range(4)}
    return dict(swaps=records,prefix=foils)


def transitions(ids,earlier,later,freq):
    before,after = ids==earlier,ids==later
    def changes(a,b):
        return dict(n=a.size,before=int(a.sum()),after=int(b.sum()),fixed=int((~a&b).sum()),
                    lost=int((a&~b).sum()),right=int((a&b).sum()),wrong=int((~a&~b).sum()))
    group = np.digitize(freq[ids],[1000,10000])
    result = {k:changes(before[group==j],after[group==j]) for j,k in enumerate(BANDS)}
    result.update(all=changes(before,after),whole=changes(before.all(1),after.all(1)))
    return result


def regressions(paths,freq):
    with np.load(paths[279]/'Copied.npz') as a,np.load(paths[279]/'Trained.npz') as b:
        ids,early,late = a['ids'],a['pred'][3,0],b['pred']
    with np.load(paths[294]/'trace.npz') as trace:
        priority = (1-trace['RootTop']).reshape(-1,4,64).sum(-1)
        assert np.isfinite(priority).all() and (np.diff(np.sort(priority),axis=1)[:,-1]>1e-9).all()
        choice = priority.argmax(1)
        np.testing.assert_array_equal(choice,trace['RootOrder'][0,:,0])
        opened = np.where(choice[:,None]==np.arange(256)//64,late[3,0],late[5,0])
        np.testing.assert_array_equal(late[3,0],trace['64'])
        np.testing.assert_array_equal(late[5,0],trace['256'])
    results = {k:transitions(ids,early,x,freq) for k,x in
               [('Trained64',late[3,0]),('Trained256',late[5,0]),('Opened',opened)]}
    with np.load(paths[263]/'Mean.npz') as f:
        ids,early = f['ids'],f['pred'][3,0]
    for k in ('Current','Both'):
        with np.load(paths[289]/(k+'-report.npz')) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            np.testing.assert_array_equal(early,f['oo'])
            for policy in ('on','nn'):
                results[k+'-'+policy] = transitions(ids,early,f[policy],freq)
    return results


def marker_counts(paths,markers):
    with np.load(paths[281]/'pairs.npz') as f:
        visible = {}
        for field,width in (('Passage',64),('Synopsis',16),('Next',16)):
            ids = f[field]
            assert ids.shape==(1040,256,width)
            ids = ids[16:].reshape(262144,width)
            visible[field] = np.column_stack([(ids==j).any(1) for j in markers]).astype('i8')
    def table(key):
        z = visible['Passage'].T@visible[key]
        return (z[:4,4:]+z[4:,:4].T).tolist()
    return {k:table(k) for k in ('Synopsis','Next')}


def votes(scores):
    assert np.isfinite(scores).all() and scores.shape[-1]==4
    best = scores>=scores.max(-1,keepdims=True)-1e-9
    return best/best.sum(-1,keepdims=True)


def family(x):
    return x.reshape(-1,4).sum(0).tolist()


def neighbors(paths,ids):
    result = {}
    for k in SEARCH:
        with np.load(paths[303]/(k+'.npz')) as f:
            w = {tag:votes(f[tag]) for tag in ('intact','neutral','scramble')}
        with np.load(paths[303]/(k+'-replay.npz')) as f:
            np.testing.assert_array_equal(w['intact'].reshape(336,4),f['votes'][0])
        with np.load(paths[303]/(k+'-read.npz')) as f:
            ok = (ids==f['decoded']).all(1).reshape(42,2,4)
        win = {tag:v.diagonal(axis1=-2,axis2=-1) for tag,v in w.items()}
        result[k] = {tag:family(v) for tag,v in win.items()}
        result[k]['joint'] = family(win['intact']*ok[:,::-1])
    return result


def unpack(wire):
    t = wire.reshape(len(wire),-1,3).astype('u2')
    a = t[...,0]+256*(t[...,1]%16)
    b = t[...,1]//16+16*t[...,2]
    return np.stack([a,b],axis=-1).reshape(len(wire),-1)


def symbols(ids,terms):
    eq = ids[:,:,:,None,:]==ids[:,::-1,None,:,:]
    assert eq.shape==terms.shape
    full = votes(terms.sum(-1))
    diff = votes(np.where(eq,0.,terms).sum(-1))
    common = eq.sum(-1)
    return dict(Cosine=full,Different=diff,Count=votes(common)),common


def coverage(w,common):
    credit = {k:v.diagonal(axis1=2,axis2=3) for k,v in w.items()}
    target = common.diagonal(axis1=2,axis2=3)>0
    none = common.max(-1)==0
    other = ~target&~none
    subsets = (target,other,none)
    n = [int(g.sum()) for g in subsets]
    return dict(n=n,credit=[float(credit['Count'][g].sum()) for g in subsets],
                by_family={k:family(v) for k,v in credit.items()},
                cases_by_family=[family(g) for g in subsets],
                bound=(n[0]+.25*n[2])/target.size,
                changed=int(np.any(w['Cosine']!=w['Different'],axis=-1).sum()))


def literal(paths):
    result = {}
    for k in CODES:
        with np.load(paths[290]/(k+'.npz')) as f:
            ids = unpack(f['wire'][:672]).reshape(2,42,2,4,-1)
        with np.load(paths[306]/(k+'.npz')) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            terms = f['terms']
            result[k] = {}
            for j,panel in enumerate(('intact','neutral')):
                w,c = symbols(ids[j],terms[j])
                np.testing.assert_array_equal(c,f['Count'][j])
                for kind,v in w.items():
                    np.testing.assert_array_equal(v,f['vote'+kind][j])
                result[k][panel] = coverage(w,c)
    return result


def qualify(paths):
    """Check row identity, official schedules, original readouts and physical packets."""
    train,freq = arc.open_corpus(paths)
    report = np.fromfile(paths[257]/'report.bin',dtype='<u2')
    rows = {}
    for key,n,d,stride in [('windows',16384,8,120),('short',2048,64,768),('long',512,256,3072)]:
        rows[key] = report[np.arange(n)[:,None]*stride+np.arange(d)]
    for n,models in ARMS.items():
        archived = load(paths[n]/'verified.json')
        draws = np.random.default_rng(2591).integers(len(train)-7,size=(10000 if n==259 else 40000,256))
        for k in models:
            with np.load(paths[n]/(k+'.npz')) as f:
                np.testing.assert_array_equal(rows['windows'],f['ids'])
                correct = rows['windows']==f['pred'][0]
                clean = archived['arms'][k]['clean']
                assert correct.mean()==clean['acc'] and correct.all(1).mean()==clean['exact']
            with np.load(paths[n]/(k+'-updates.npz')) as f:
                np.testing.assert_array_equal(draws,f['starts'])
        del draws
    for n,key,models in [(263,'short',('Mean','Vector')),(279,'long',('Copied','Trained'))]:
        assert set(np.digitize(freq[rows[key]],[1000,10000]).ravel())=={0,1,2}
        for k in models:
            with np.load(paths[n]/(k+'.npz')) as f:
                np.testing.assert_array_equal(f['ids'],rows[key])
                y = f['pred'][-1]
                assert np.array_equal(y[1],np.roll(y[0],len(y[0])//2,axis=0))
                assert (y[0]==rows[key]).sum()>(y[1]==rows[key]).sum() or k=='Copied'
    pieces = [bytes.fromhex(x) for x in load(paths[257]/'pieces.json')]
    markers = np.array([pieces.index((' '+word).encode()) for word in ANIMALS])
    with np.load(paths[290]/'panel.npz') as f:
        rows['animals'] = original = f['ids'][0]
        pos = f['pos']
        np.testing.assert_array_equal(markers,f['markers'])
        np.testing.assert_array_equal(original[np.arange(336),pos],np.tile(markers,42))
        np.testing.assert_array_equal(f['ids'][1,np.arange(336),pos],np.full(336,pieces.index(b' pet')))
        assert len(set(map(bytes,original)))==336
    for key in CODES:
        with np.load(paths[290]/(key+'.npz')) as a,np.load(paths[306]/(key+'.npz')) as b:
            ids = unpack(a['wire'][:672]).reshape(2,42,2,4,-1)
            np.testing.assert_array_equal(ids,b['ids'])
            count = (ids[:,:,:,:,None,:]==ids[:,:,::-1,None,:,:]).sum(-1)
            np.testing.assert_array_equal(votes(count),b['voteCount'])
    return rows,freq,markers


def observations():
    from test_subword_recheck import controls
    tested = controls()
    counts = dict(prior=len(arc.PINS),panels=4,bands=len(BANDS),votes=len(CODES),**tested)
    cfg = load(arc.SPEC)
    gates = cfg['input']+cfg['control']+cfg['measurement']
    assert counts.keys()=={g['group'] for g in gates}
    for g in gates:
        assert g['op']=='==' and g['limit']==0 and counts[g['group']]>=g['min_count']
    return [dict(group=g['group'],metric=g['metric'],value=0,count=counts[g['group']]) for g in gates]


def known(result):
    z = result
    x = z['phrases']
    m = z['changes']['Trained64']
    p = z['changes']['Both-on']['whole']
    y = z['literal']['Synopsis48']['intact']
    return dict(in_train=[z['in_train'][k] for k in ('windows','short','long','animals')],
                sampled=[x[k]['sampled']['n'] for k in ('Mean','G4')],
                absent_whole=[x[k]['absent']['exact'] for k in ('Mean','G1','G2','G4')],
                absent_G4_tokens=x['G4']['absent']['correct'],
                G1_exact=[x['G1'][k]['exact'] for k in ('sampled','total')],
                splice=[[z['swaps'][k][v]['correct'] for v in ('original','decoded')]
                        for k in ('Mean','Vector','Trained')],
                middle=[m[BANDS[1]][k] for k in ('n','before','after','lost','fixed')],
                common_net=m[BANDS[2]]['fixed']-m[BANDS[2]]['lost'],
                middle_long=[z['changes'][k][BANDS[1]]['after'] for k in ('Trained256','Opened')],
                old_perfect=[p[k] for k in ('before','lost','fixed')],
                Both=[z['animals']['Both'][k] for k in ('intact','neutral','scramble')],
                Synopsis=np.diag(z['markers']['Synopsis']).tolist(),
                coverage=y['n'],credit=y['credit'],changed=y['changed'])


def write(path,data):
    with path.open('x') as f:
        json.dump(data,f,allow_nan=False,sort_keys=True)
        f.write('\n')


def main(mode,out,paths):
    assert mode in ('preflight','run','verify')
    cfg = arc.bind(paths)
    rows,freq,markers = qualify(paths)
    cfg['observations'] = observations()
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return write(out/'setup.json',cfg)
    assert load(out/'setup.json')==cfg
    mask = masks(paths,rows,freq)
    file = out/'membership.npz'
    if mode=='run':
        with file.open('xb') as f:
            np.savez(f,**mask)
    else:
        with np.load(file) as f:
            assert set(f)==mask.keys()
            for k,v in mask.items():
                np.testing.assert_array_equal(v,f[k],strict=True)
    result = dict(setup=digest(out/'setup.json'),raw={'membership':digest(file)},
                  in_train={k:int(mask[k].sum()) for k in rows},phrases=phrases(paths,mask),
                  **swaps(paths),changes=regressions(paths,freq),
                  markers=marker_counts(paths,markers),animals=neighbors(paths,rows['animals']),
                  literal=literal(paths))
    result.update(arc.verdict(known(result)))
    print('reproduction',result['decision'],result['observed'])
    if mode=='verify':
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==3+len(arc.PINS)
    main(sys.argv[1],Path(sys.argv[2]),dict(zip(arc.PINS,map(Path,sys.argv[3:]),strict=True)))

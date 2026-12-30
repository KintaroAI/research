"""F285. Compare both actor orders and object foils without treating reuses as independent."""
from collections import Counter
from functools import lru_cache
import math
import re
import numpy as np

from handoff_panel import NOUNS,SEED,SIZES,event

ARMS = ('Next','Synopsis','Shift')
READERS = ('F258','F263',*[k+a for k in ('F283','F284','Root') for a in ARMS])
DIMS = dict(object=[0,1],roles=[0,2],both=[0,1,2,3])
PRIMARY = 'F284Synopsis'


def lexical_rows(panel,pieces,parser):
    """Build lexical features and fixed actor/dictionary controls from raw strings."""
    lex = {}
    for s in SIZES:
        events = event(panel,s,panel[s])
        args,valid = parser.fields(s,events)
        assert valid.all()
        concept = {parser.id[w]:j//2 for j,w in enumerate(NOUNS)}
        desc = []
        for row,clause,(a,b,n) in zip(panel[s],events,args,strict=True):
            text = b''.join(pieces[k] for k in row).decode().lower()
            word = Counter(re.findall('[a-z]+',text))
            ids = Counter(row.tolist())
            first = clause[1 if s in 'qr' else 4]
            desc.append((word,ids,{text[j:j+3] for j in range(len(text)-2)},first,
                         int(a),int(b),int(n),concept[n]))
        lex[s] = desc
    return lex


def controls(panel,lex,fields):
    q,p = fields
    def cos(a,b):
        return sum(v*b[k] for k,v in a.items())/math.sqrt(
            sum(v*v for v in a.values())*sum(v*v for v in b.values()))
    labels = ('Word','ID','Trigram','First','Verb','Oracle','Flipped')
    out = np.empty((len(labels),len(panel['cells']),4,4))
    for i,(qa,pa) in enumerate(zip(panel[q+'i'],panel[p+'i'],strict=True)):
        for j,qi in enumerate(qa):
            w,x,t,f,a,b,n,c = lex[q][qi]
            for k,pi in enumerate(pa):
                v,y,u,g,d,e,m,l = lex[p][pi]
                same = (a,b)==(d,e)
                out[:,i,j,k] = [cos(w,v),cos(x,y),len(t&u)/len(t|u),f==g,
                                int(same)+int(n==m),same and c==l,(a,b)==(e,d) and c==l]
    return dict(zip(labels,out,strict=True))


def matrix(panel,features,fields,center=True):
    def gather(s):
        z = features[s].astype('f8')
        if center:
            z -= features['calp' if s=='p' else 'calq'].mean(0,dtype='f8')
        z /= np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-30)
        return z[panel[s+'i']]
    q,p = map(gather,fields)
    return q@p.transpose(0,2,1)


def flip_order(labels):
    return labels.argsort(axis=1)


def aligned(panel,raw):
    """Orient by true labels only after ranking scores have been materialized."""
    assert raw.shape==(len(panel['oq']),4,4) and np.isfinite(raw).all()
    q,p = (flip_order(panel[k]) for k in ('oq','op'))
    direct = raw[np.arange(len(raw))[:,None,None],q[:,:,None],p[:,None,:]]
    either = np.stack([direct,direct.transpose(0,2,1)],axis=1)
    # Relative candidate labels are correct, wrong object, wrong roles, both wrong.
    rel = np.arange(4)[:,None]^np.arange(4)
    return np.take_along_axis(either,rel[None,None],axis=-1)


def votes(oriented,which):
    m = oriented[...,DIMS[which]]
    winners = m>=m.max(axis=3,keepdims=True)-1e-9
    return winners/winners.sum(axis=3,keepdims=True),m[...,0]-m[...,1:].max(axis=3)


def analytic(panel,data):
    corr = aligned(panel,data['Oracle'])
    for task in DIMS:
        assert np.all(votes(corr,task)[0][...,0]==1)
        assert np.all(votes(corr*0,task)[0][...,0]==1/len(DIMS[task]))
    assert np.all(votes(aligned(panel,data['Flipped']),'roles')[0][...,0]==0)
    for k in ('ID','Word'):
        assert np.all(votes(aligned(panel,data[k]),'both')[0]==.25)
    assert np.all(votes(aligned(panel,data['Verb']),'roles')[0][...,0]==1)
    assert np.all(votes(aligned(panel,data['Verb']),'object')[0][...,0]==.5)
    keep = panel['cells'][:,2]==panel['cells'][:,3]
    shortcut = votes(aligned(panel,data['First']),'roles')[0][...,0]
    assert np.all(shortcut[keep]==1) and np.all(shortcut[~keep]==0) and shortcut.mean()==.5
    # Different row and column permutations must preserve all aligned scores.
    alt = dict(oq=panel['oq'][:,[1,3,0,2]],op=panel['op'][:,[3,0,2,1]])
    for scores in data.values():
        shifted = scores[:,[1,3,0,2]][:,:,[3,0,2,1]]
        np.testing.assert_array_equal(aligned(panel,scores),aligned(alt,shifted))


@lru_cache(maxsize=1)
def draws():
    rng = np.random.default_rng(SEED)
    def weights(n):
        ix = rng.integers(n,size=(5000,n))
        return np.eye(n)[ix].sum(1)
    a,b = weights(12),weights(8)
    return (a[:,:,None]*b[:,None,:]).reshape(5000,96)/96


def interval(values):
    x = values.reshape(12,8,-1).mean(2)
    draws_at = draws()@x.ravel()
    drop = (x.sum()-x.sum(axis=1))/88
    return dict(estimate=float(x.mean()),ci95=np.quantile(draws_at,[.025,.975]).tolist(),
                worst_drop_row=float(drop.min()))


def strata(values):
    x = values.reshape(12,8,2,2,4)
    def group(d):
        return x.mean(axis=tuple(t for t in range(5) if t!=d)).tolist()
    grid = x.mean(axis=(0,1,4))
    return dict(nouns=group(0),actors=group(1),position=group(4),grammar=grid.tolist(),
                same=float(np.trace(grid)/2),opposite=float(np.trace(grid[::-1])/2))


def decoded(panel,reads,parser):
    summary,available = {},{}
    for s in SIZES:
        truth = event(panel,s,panel[s])
        got = event(panel,s,reads[s])
        assert got.shape==truth.shape and got.dtype.kind in 'iu' and got.max()<10000
        expect,ok = parser.fields(s,truth)
        actual,valid = parser.fields(s,got)
        assert ok.all()
        same = actual==expect
        args = available[s] = valid&same.all(1)
        summary[s] = dict(arguments=float(args.mean()),invalid=float((~valid).mean()),
                          roles=float((valid&same[:,:2].all(1)).mean()),
                          noun=float((valid&same[:,2]).mean()),
                          wrong=float((valid&~args).mean()),exact=float((truth==got).all(1).mean()),
                          event_tokens=float((truth==got).mean()),tokens=float((reads[s]==panel[s]).mean()))
    return summary,available


def objectives(panel,fields,available):
    q,p = fields
    bank = {}
    for name,bits in available.items():
        def destination(s,key):
            ids = np.take_along_axis(panel[s+'i'],panel[key].argsort(1),1)
            return bits[s][ids]
        bank[name] = np.stack([destination(p,'op'),destination(q,'oq')],axis=1)
    return bank


def decode_source(method):
    if method=='F258':
        return None
    for a in ARMS:
        if method in ('F284'+a,'Root'+a):
            return a
    return 'F263' if method in READERS else None


def measure(panel,sim,reader,available):
    relative = aligned(panel,sim)
    metrics,rows,storage = {},{},dict(sim=sim)
    source = decode_source(reader)
    for task,choices in DIMS.items():
        v,m = votes(relative,task)
        storage[task] = np.rint(v*12).astype('u1')
        assert np.all(storage[task].sum(axis=3)==12)
        hit = v[...,0]
        avg = rows[task] = hit.mean(axis=(1,2))
        report = metrics[task] = dict(**interval(avg),**strata(avg),
            forward=float(hit[:,0].mean()),backward=float(hit[:,1].mean()),
            ties=int((v.max(axis=3)<1.).sum()),strict=int((hit==1).sum()),
            margin=dict(mean=float(m.mean()),**strata(m.mean(axis=(1,2)))),
            fractions=v.mean(axis=(0,1,2)).tolist(),
            complete=float((hit==1).all(axis=(1,2)).mean()))
        if source is not None:
            joint = report['joint'] = {}
            for key in dict.fromkeys([source,'F263']):
                ok = available[key]
                paired = hit*ok
                baseline = ok.astype('f8')/len(choices)
                joint[key] = dict(estimate=float(paired.mean()),forward=float(paired[:,0].mean()),
                                  backward=float(paired[:,1].mean()),uniform=float(baseline.mean()),
                                  gain=interval((paired-baseline).mean(axis=(1,2))))
    return metrics,rows,storage


def effects(rows):
    return {reader:{k:interval(x-r[k]) for k,x in rows[PRIMARY].items()}
            for reader,r in rows.items() if reader!=PRIMARY}


def decision(main,delta,spread):
    x = main[PRIMARY]
    def threshold(k):
        v = x[k]
        return (v['estimate']>=.6 and v['ci95'][0]>.5 and
                min(v['forward'],v['backward'])>.5)
    topic = threshold('object')
    roles = threshold('roles') and min(x['roles']['same'],x['roles']['opposite'])>.5
    both = x['both']['ci95'][0]>.5 and x['both']['estimate']>.5
    gain = min(delta[k]['both']['ci95'][0] for k in ('F284Shift','Trigram'))>0
    stable = not any(spread[PRIMARY][s]['collapsed'] for s in 'qp')
    passed = topic and roles and both and gain and stable
    detail = x['both']['joint']['Synopsis']['gain']['estimate']>0
    return dict(object_pass=topic,role_pass=roles,both_pass=both,gain_pass=gain,
                detail_over_uniform=detail,spread_pass=stable,
                adapt_gain=delta['F283Synopsis']['both']['ci95'][0]>0,
                decision='success' if passed else 'negative')

"""F543. Controls independent of reporting outcomes, including literal single-query replays."""
import torch
import numpy as np
import recsa_contindex as index
import recsa_contread as read
import recsa_contmeasure as measure
import recsa_protect as floor
import recsa_wordsearch as old_search
from recsa_deliver import forward
from recsa_transferage import intervention
from recsa_contstory import N,Q,COUNT,PILOT,GROUPS,EQ,F534,F541

BATCH = 4


def gpu(x):
    return torch.as_tensor(np.asarray(x,dtype=np.int64),device='cuda')


def cpu(y):
    return y.float().cpu().numpy()


def address(q,pos):
    if pos is not None:
        return intervention(q,pos,'Scan')
    return np.column_stack((q*0,q-128,q*0-1))


def literal(reader,x,q,slots):
    blocks = []
    assert len(q)%BATCH==0
    for i in range(0,len(q),BATCH):
        sl = slice(i,i+BATCH)
        preds,_ = forward(reader,gpu(x[sl,:N]),gpu(q[sl]),gpu(slots[sl]))
        blocks.append(cpu(preds))
    return np.concatenate(blocks)


def loss(z,y):
    logits = z.astype('f8')
    return np.logaddexp.reduce(logits,axis=-1)/np.log(2.)-logits[np.arange(len(y)),y]/np.log(2.)


def previous(root,reader,locator):
    folder = root/F534
    x = np.load(folder/'panel.npz')['ids'][96:100]
    with np.load(folder/'Transfer.npz') as raw:
        logits = raw['logits']
        q = np.full(BATCH,16382)
        for method in ('Age4','Hard'):
            z = literal(reader,x,q,raw[method+'_address'][:BATCH])
            EQ(z,logits[raw[method+'_idx'][:BATCH]])
        b = raw['borders'][:49]
        key = raw['key'][:b[-1]]
        question = raw['query']
        # Keep the original key and query batch shapes.
        k = old_search.locator.embed(locator,key,0)[0]
        h = old_search.locator.embed(locator,question,1)[0]
        selected = gpu(np.repeat(np.arange(48),np.diff(b)))
        score = (h[selected]*k).sum(1).cpu().numpy()
        EQ(score,raw['Hard_score'][:b[-1]])
        probs = [floor.probability(logits[raw[k+'_idx']]) for k in ('Age4','Hard')]
    with np.load(root/F541/'Transfer.npz') as old:
        a,r = probs
        c = floor.factors(a,r,[.05])[.05]['Floor']
        EQ(c,old['0.05Floor_scale'])


def oracle(reader,panel,lex):
    keys = panel['cue'][:PILOT]
    docs = np.flatnonzero((keys>=0).any(1))[:64]
    assert len(docs)==64
    ix = (keys[docs]>=0).argmax(1)
    q = Q[ix]
    pos = keys[docs,ix].astype('i8')
    x = panel['Interrupted'][docs]
    for line,where in zip(x,pos,strict=True):
        assert where in index.views(line,lex)[0]
    y = panel['target'][docs,ix]
    EQ(y,x[np.arange(len(x)),pos])
    out = dict(docs=docs,q=q,pos=pos,y=y)
    for name,center in [('Base',None),('TrueGroup',pos),('Wrong',pos^64)]:
        out[name] = literal(reader,x,q,address(q,center))
    gain = {key:float((loss(out[key],y)-loss(out['TrueGroup'],y)).mean()) for key in ('Base','Wrong')}
    print('literal supplied-address savings',gain,flush=True)
    return gain,out


def projection(z):
    # Independent full-size distributions, no labels.
    raw = cpu(z[0])
    a = floor.probability(raw[0])
    before,new = measure.forecast(z)
    for j in (1,2):
        r = floor.probability(raw[j])
        c = floor.factors(a,r,[.05])[.05]['Floor']
        p = floor.apply(a,r,'Floor',.05,c)
        np.testing.assert_allclose(before['scale'][0,j-1].cpu().numpy(),c,rtol=0.,atol=floor.TOL)
        np.testing.assert_allclose(new[0,j-1].cpu().numpy(),p,rtol=0.,atol=floor.TOL)
        EQ(before['top'][0,j+2].cpu().numpy(),p.argmax(1))


def compare(z,ref,y):
    d = np.abs(z-ref)
    abs_cost = np.abs(loss(z,y)-loss(ref,y))
    first = (z.argmax(1)==ref.argmax(1))
    return dict(max=float(d.max()),mean_cost=float(abs_cost.mean()),first=int(first.sum()),
                positions=int(np.count_nonzero(np.any(d>0,axis=1))),entries=int(np.count_nonzero(d)))


def equivalent(records):
    return all(v['max']<=.25 and v['mean_cost']<=.002 and v['first']>=.995*COUNT
               for row in records.values() for v in row.values())


def trial(reader,locator,x,lex):
    found = index.lookup(locator,lex,x,True)
    original = read.forecasts(reader,gpu(x[:,:N]),gpu(found['at']))
    projection(original)
    # Each edit starts after the last verified question of its own history.
    limits = (0,31,63,96)
    altered = x.copy()
    for i,j in enumerate(limits):
        altered[i,Q[j]+1:] = (altered[i,Q[j]+1:]+1234)%10000
    later = index.lookup(locator,lex,altered)
    changed = read.forecasts(reader,gpu(altered[:,:N]),gpu(later['at']))
    EQ(found['key'],later['key'])
    for i,j in enumerate(limits):
        EQ(found['query'][i,:j+1],later['query'][i,:j+1])
        EQ(found['at'][i,:,:j+1],later['at'][i,:,:j+1])
        assert torch.equal(original[i,:,:j+1],changed[i,:,:j+1])
    record = {}
    rows = np.repeat(x[:1],COUNT,axis=0)
    fields = dict(at=found['at'][0],fast=cpu(original[0]))
    for arm,method in enumerate(read.ARMS):
        pos = found['at'][0,arm-1] if arm else None
        ref = literal(reader,rows,Q,address(Q,pos))
        fields[method] = ref
        record[method] = compare(fields['fast'][arm],ref,x[0,Q+1])
    return record,fields


@torch.no_grad()
def controls(root,reader,locator,panel,lex):
    previous(root,reader,locator)
    print('F534 prior query, logits, F541 scale replayed',flush=True)
    benefits,arrays = oracle(reader,panel,lex)
    drift = {}
    for group in GROUPS:
        drift[group],sample = trial(reader,locator,panel[group][:4],lex)
        arrays.update({group+'_'+key:v for key,v in sample.items()})
        print(group,'BF16 replay against literal',drift[group],flush=True)
    return benefits,drift,arrays

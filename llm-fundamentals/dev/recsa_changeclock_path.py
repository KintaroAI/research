"""F585. Offline causal batches with physical compaction before the first remote step."""
from time import perf_counter
import numpy as np
import torch
from recsa_locator import embed
from recsa_contindex import tree_search
from recsa_partition import levels
from recsa_phase_data import CENTERS,OFFSET,QUERY,prompt,visible
from recsa_permute_data import H
from recsa_reconnect_read import logits
from recsa_changeprice_model import features,evaluate,preceding
from recsa_changeprice_score import forecast
from recsa_lookback_policy import local
from recsa_echo_index import recall,estimate
from subword_common import fingerprint

ARMS = ('Original','Peak','Detect','Never')
TAGS = ('Intact','Interrupted')
STAGES = ('permission','encode','search','tree','blend')
eq = np.testing.assert_array_equal


def capacity(n,step):
    return (n+step-1)//step*step


def build(loc,x):
    torch.cuda.synchronize()
    a = perf_counter()
    tokens = x[:,CENTERS[:,None]+OFFSET]
    keys = embed(loc,tokens.reshape(-1,48),0)[0].cpu().numpy().reshape(len(x),1024,-1)
    b = perf_counter()
    trees = [levels(row,'Group',0) for row in keys]
    c = perf_counter()
    return trees,np.array([fingerprint(v) for v in keys]),[b-a,c-b]


def predict(lm,tokens):
    assert len(tokens)%32==0
    rows = []
    for t in torch.as_tensor(tokens,device='cuda',dtype=torch.long).split(32):
        z = logits(lm,t)
        y = z.gather(2,t[:,-32:,None])[:,:,0].double()
        rows.append(torch.stack([y,z.double().logsumexp(2)],2))
    prices = torch.cat(rows).cpu().numpy()
    return (prices[:,:,1]-prices[:,:,0])/np.log(2.)


def common(lib,lm,x):
    # One shared set of fresh local costs and votes for each round.
    torch.cuda.synchronize()
    a = perf_counter()
    end = np.full(len(x),512)
    r = {}
    for n in (32,96,512):
        r[f'Local{n}'] = predict(lm,prompt(x,end,n)).reshape(-1,128)
    r['Local'] = local(r)
    b = perf_counter()
    for n in (96,512):
        r[f'V{n}'] = predict(lm,visible(x,end,n))
    c = perf_counter()
    f = np.pad(x,((0,0),(530,0)),constant_values=65535)
    for name,n in (('NearVotes',512),('FullVotes',16384)):
        r[name] = np.stack([recall(lib,row,H+530,512,n) for row in f])
    r['Anchor'] = np.stack([estimate(lib,y,e)[0] for y,e in
                        zip(r['Local512'].reshape(-1,512),r['NearVotes'],strict=True)])
    d = perf_counter()
    return r,[b-a,c-b,d-c]


def alarm(arm,r,fit):
    n = len(r['Local'])//4
    if arm=='Never':
        return np.zeros((n,16),bool)
    past = (r['Local96']-r['Local512']).reshape(-1,4,32).sum(2)
    now = (r['V96']-r['V512']).sum(1)
    old = (np.column_stack((now,past[:,:3])).cumsum(1)<4).reshape(n,16)
    if arm=='Original':
        return old
    advantage = (r['Local512']-r['Local']).reshape(n,16,32).sum(2)
    four = np.c_[np.zeros(n),advantage[:,:-1]].cumsum(1)>=4
    if arm=='Peak':
        prev = np.concatenate((r['V512'][::4,None],r['Local512'].reshape(n,16,32)[:,:-1]),1)
        event = prev.max(2)>fit['cuts'][1]
    else:
        assert arm=='Detect'
        z = evaluate(fit,features(*preceding(r)))
        event = z.reshape(n,16)>fit['cuts'][0]
    return old&(four|event)


def execute(lm,loc,lib,x,trees,r,fit,arm):
    a = perf_counter()
    calls = alarm(arm,r,fit)
    row,block = np.nonzero(calls)
    n = len(row)
    loc_n,lm_n = capacity(n,128),capacity(n,32)
    b = perf_counter()
    if n:
        tick = H+block*32
        questions = np.zeros((loc_n,32),'u2')
        questions[:n] = x[row[:,None],tick[:,None]+QUERY]
        vectors = np.concatenate([embed(loc,chunk,1)[0].cpu().numpy()
                                  for chunk in np.split(questions,loc_n//128)])[:n]
        c = perf_counter()
        found = np.empty(n,'i4')
        work = np.empty(n,'i4')
        breaks = np.r_[0,np.nonzero(np.diff(row))[0]+1,n]
        for start,end in zip(breaks[:-1],breaks[1:],strict=True):
            sl = slice(start,end)
            leaf,work[sl] = tree_search(trees[row[start]],vectors[sl].astype('f8'))
            found[sl] = CENTERS[leaf[:,0]]
        d = perf_counter()
        left = np.clip(found//8*8-60,0,15616)
        data = np.zeros((lm_n,192),'u2')
        data[:n,:128] = x[row[:,None],left[:,None]+np.arange(128)]
        data[:n,128:] = x[row[:,None],tick[:,None]+np.arange(-32,32)]
        prices = predict(lm,data)[:n]
    else:
        c = d = b
        found = np.zeros(0,'i4')
        work = np.zeros(0,'i4')
        prices = np.empty((0,32))
    e = perf_counter()
    # Poison all skipped slots so accidental use fails in blending.
    tree = np.full_like(r['Local'],np.nan)
    tree.reshape(-1,32)[calls.ravel()] = prices
    cost = forecast(lib,r|dict(Tree=tree),arm,calls)
    f = perf_counter()
    return dict(calls=calls,address=found,work=work,tree=prices,cost=cost,
                capacity=np.array([n,loc_n,lm_n])),[b-a,c-b,d-c,e-d,f-e]

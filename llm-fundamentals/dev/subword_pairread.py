"""F488. Does preserving the lexical shortlist preserve predictive benefit?"""
from pathlib import Path
import sys

import numpy as np
import torch

import pairread_data as data
import pairread_score as score
from subword_common import HERE,digest,load,observations,write
from subword_countwords import store
from subword_open import reader
from subword_trust import ref,frozen
from subword_silence import bits

SPEC = HERE.parent/'tasks/00476-subword-pairread.json'
MODULES = ('pairread_data','pairread_score','subword_pairread','test_subword_pairread',
           'audit488','subword_silence','silence_rule','posting_budget','subword_common',
           'subword_countwords','subword_open','subword_indirect','subword_trust')
eq = np.testing.assert_array_equal
N = data.N


def observed(lm,x,q):
    assert x.shape==(len(q),8,64) and q.shape[1]==32
    prices = ref.price(lm,x.reshape(-1,64),np.repeat(q,8,axis=0))
    return prices.reshape(len(q),8,32,2)


def forecast(lm,x,q,target):
    return ref.price(lm,np.column_stack((x,q)),target)


def control(lm,paths,packet,cuts):
    text = packet['text']
    q,target = text[:,64:96],text[:,96:]
    eq(ref.price(lm,q,target),packet['Recent'],strict=True)
    for x in (text[:32],text[:32,:96],text[:32,64:]):
        ref.causal(lm,x)
    with np.load(paths[457]/'records.npz') as z:
        eq(z['text'],text)
        eq(z['source'],packet['source'])
        mapping = z['records'][0]
        indices = np.arange(N)*65536

        def match(prefix,identifiers,measured):
            pool = z[prefix+'Code']
            address = np.searchsorted(pool,identifiers)
            eq(pool[address],identifiers)
            eq(z[prefix+'Price'][address],measured,strict=True)

        for kind in ('Present','Missing'):
            slots = z[kind+'Lexical']
            prices = observed(lm,packet['source'][slots],q)
            match('Observed',indices[:,None]+mapping[slots],prices)
            choice = score.rank(prices,slots,cuts)
            key = 'Bookends'+kind+'Literal'
            for k,label in [('winner','Slot'),('gap','Gap')]:
                eq(np.tile(choice[k],(6,1)),z[key+label])
            other = forecast(lm,packet['source'][choice['winner']],q,target)
            match('Future',indices+mapping[choice['winner']],other)
    reports = []
    for start in (0,768):
        select = slice(start,start+128)
        old = text[select,:64]
        recent = float(bits(packet['Recent'][select]).mean())
        known,wrong = [float(bits(forecast(lm,r,q[select],target[select])).mean())
                       for r in (old,np.roll(old,1,axis=0))]
        assert min(recent,wrong)-known>=.02
        reports.append(dict(recent=recent,known=known,rotated=wrong))
    return reports


def qualify(lm,paths,packet,cuts,out,cfg):
    from test_subword_pairread import fixtures
    fixtures()
    pilot = control(lm,paths,packet,cuts)
    assert frozen(lm)==cfg['reader']
    size = dict(archives=7,support=3072,references=3072,supplied=256,
                causal=96,permissions=4,cost=4,paired=4)
    cfg.update(pilot=pilot,observations=observations(SPEC,{k:(0,n) for k,n in size.items()}))
    print('Reproduced F457 exact prices, F471 references, F479 and F481 source controls',pilot,flush=True)
    write(out/'setup.json',cfg)


def commit(lm,x,ids,slots,q,order,cuts):
    """Only observed queries and shortlisted records cross this boundary."""
    raw = observed(lm,x[ids[order]],q[order])[np.argsort(order)]
    choices = score.rank(raw,slots,cuts)
    return dict(observed=raw,slots=slots,ids=ids,**choices)


def predict(lm,packet,tables,blocks,order,locked,save):
    text = packet['text']
    q,target = text[:,64:96],text[:,96:]
    undo = np.argsort(order)
    recent = ref.price(lm,q[order],target[order])[undo]
    eq(recent,packet['Recent'],strict=True)
    known = forecast(lm,text[order,:64],q[order],target[order])[undo]
    save('references',dict(recent=recent,known=known))
    clock = score.interval()
    results = {}
    for n in data.SIZES:
        banks = []
        for b in (0,1):
            group = locked[n,b]
            for k,r in group.items():
                slot = r['ids'][np.arange(N),r['index']]
                price = forecast(lm,blocks[b][slot[order]],q[order],target[order])
                r['future'] = price[undo]
                save(f'n{n}b{b}-{k}',r)
            banks.append(score.outputs(group,tables[n,b],bits(recent),bits(known)))
        paired = score.combine(banks)
        save(f'n{n}-paired',paired)
        results[str(n)] = score.assess(paired,clock)
        print('Measured',n,results[str(n)]['decision'],flush=True)
    overlap = data.duplicates(blocks,target)
    save('overlap',overlap)
    return dict(results=results,recent=float(bits(recent).mean()),
                known=clock((bits(recent)-bits(known)).mean(1)),
                overlap={k:int(v.sum()) for k,v in overlap.items()},
                decision=score.verdict(results))


@torch.no_grad()
def main(mode,out,root):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.12)
    out.mkdir(exist_ok=True,parents=True)
    paths,packet,proof,cuts = data.inputs(root)
    assert proof['device']==torch.cuda.get_device_name() and proof['torch']==str(torch.__version__)
    assert proof['numpy']==np.__version__ and '4090' in proof['device']
    codes = dict(proof['code'])
    codes.update({k:digest(HERE/(k+'.py')) for k in MODULES})
    cfg = dict(code=codes,spec_sha256=digest(SPEC),device=proof['device'],torch=str(torch.__version__),
               numpy=np.__version__,reader=proof['reader'],cuts=cuts,
               sources={str(i):h for i,(_,h) in data.PINS.items()})
    blocks = data.pools(paths,packet)
    tables = data.banks(paths,packet,blocks,mode=='preflight')
    lm = reader('Dense',paths[258],None,None).requires_grad_(False)
    assert frozen(lm)==cfg['reader']
    if mode=='preflight':
        return qualify(lm,paths,packet,cuts,out,cfg)
    setup = out/'setup.json'
    base = load(setup)
    assert all(k['value']==0 for k in base.pop('observations'))
    assert len(base.pop('pilot'))==2 and cfg==base
    verify = mode=='verify'
    order = np.arange(N)[::-1] if verify else np.arange(N)
    raw,locked = {},{}

    def save(tag,payload):
        raw[tag] = store(out,tag,payload,verify)[0]

    q = packet['text'][:,64:96].copy()
    for n in data.SIZES:
        for b in (0,1):
            t = tables[n,b]
            locked[n,b] = {k:commit(lm,blocks[b],t[k+'IDs'],t[k+'Rank'],q,order,cuts)
                           for k in data.METHODS}
        print('Locked finalist choices and permission for both banks',n,flush=True)
    report = predict(lm,packet,tables,blocks,order,locked,save)
    assert frozen(lm)==cfg['reader']
    report.update(raw=raw,setup=digest(setup))
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)
    print('Exact passage forecasts',report['decision'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4 and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))

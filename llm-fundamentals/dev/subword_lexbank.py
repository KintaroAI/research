"""F478. Confirm literal reranking on separate interrupted stories and 2x the bank."""
from pathlib import Path
import sys

import numpy as np
import torch

import lexbank_index as index
import lexbank_panel as panel
import lexbank_probe as probe
import subword_lexvote as prior
import subword_pageclose as original
import subword_runs as pricing
import subword_timefold as reader
from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00466-subword-lexbank.json'
PIN = 'a83b74c83ef0224687d911fcb38e938dab3318f985c4cdd236be460600032504'
CODE = sorted(set(prior.CODE)|{'suffix_panel','recall_panel','freshnames_panel','resume_panel',
        'story_corpus','subword_recheck','audit311','lexbank_panel','lexbank_index',
        'lexbank_probe','subword_lexbank','test_subword_lexbank','audit478'})
eq = np.testing.assert_array_equal
read = prior.read


def inputs(root):
    previous,paths,panels,fixed,models,_,letters = prior.inputs(root)
    src = root/'exp_00472/001_lexvote'
    assert digest(src/'verified.json')==PIN
    parent = load(src/'verified.json')
    assert parent==load(src/'scores.json') and parent['setup']==digest(src/'setup.json')
    assert digest(src/'timings.json')==parent['timing_sha']
    for tag,h in parent['raw'].items():
        assert digest(src/(tag+'.npz'))==h
    old = load(src/'setup.json')
    assert all(old[k]==v for k,v in previous.items())
    base = bind(root/'exp_00257/001_corpus',SPEC,CODE)
    base.update(f472=PIN,frozen=old['frozen'],rule=old['rule'],letters=old['letters'])
    return base,models,letters,(src,paths,panels,fixed)


def reproduce(src,paths,panels,fixed):
    for b in (0,1):
        _,q,_,key,v = prior.prior.bank(paths['F460'],fixed,'F460',panels['F460'],b)
        tag = f'F460-b{b}-64-'
        ref = read(src/(tag+'features.npz'))
        for k in ('Even','Literal','Blend'):
            computed = index.decide(k,q,ref['short'],ref,None,key,v)
            eq(computed,read(src/(tag+k+'.npz'))['final'],strict=True)
    print('Matched 6 F472 finalist vectors',flush=True)


def encodings(model,x,q):
    start = reader.encode(model,x[:,:64])
    end = reader.encode(model,x[:,64:])
    key = reader.index.combine(end,start)
    v = reader.encode(model,q)
    return dict(earlier=start,anchor=end,key=key,v=v)


def qualify(out,base,models,letters,previous,prepared):
    from test_subword_lexbank import Controls
    test = Controls()
    test.test_postings()
    test.test_shift()
    test.test_cost()
    test.test_aggregation()
    test.test_guards()
    reproduce(*previous)
    data,rows,screen = prepared
    n = len(data['active'])
    pilot = [original.pilot(models[0],p) for p in np.split(data['pilot'],2)]
    p = data['pilot']
    x = panel.material(data,0)
    q = p[:,224:320]
    # Use pilot queries only. The scored query paths are withheld until admission.
    enc = encodings(models[1],x,np.tile(q,(2,1)))
    eq(enc['v'][:256],enc['v'][256:])
    tree,ledger = index.folded(x,enc['key'])
    size = index.exhaustive(tree,enc['v'][[0,128]])
    # Known missing sources in this bank. Check the fully priced
    # first choices under the exact reader and test order reversal.
    view = index.shortlist(tree,enc['v'][:256])['short'][:,:2]
    a = pricing.price(models[0],x,q,view,base['rule'])
    b = pricing.price(models[0],x,q[::-1].copy(),view[::-1].copy(),base['rule'])
    for k in a:
        eq(a[k],b[k][::-1],strict=True)
    assert set(map(bytes,x[:,64:])).isdisjoint(map(bytes,p[:,64:128]))
    assert pricing.frozen(models)==base['frozen']
    counts = dict(sources=2,disjoint=panel.N+n//2+256,support=n,pilot=len(q),prior=6,
                  size=size,postings=2,paired=2,limits=8,cost=6)
    write(out/'rows.json',rows)
    base.update(pilot=pilot,screen=screen,origins=digest(out/'rows.json'),
                sources=store(out,'sources',data,False)[0],probe=fingerprint(ledger),
                observations=observations(SPEC,{k:(0,n) for k,n in counts.items()}))
    write(out/'setup.json',base)
    print('Qualified',n,'balanced sources, checked exhaustive search and pilot prices',flush=True)


def restore(traces,ids):
    undo = np.argsort(ids)
    return {k:v[undo] for k,v in traces.items()}


def route(models,x,q,ids,letters,rule,b,save):
    """Receives only observed text. No mappings, hidden intervals or answers."""
    tag = f'b{b}-'
    keys = encodings(models[1],x,q[ids])
    save(tag+'keys',dict(keys,v=keys['v'][np.argsort(ids)]))
    build,candidates,final,times,cost = index.search(x,q[ids],keys['key'],keys['v'],letters)
    save(tag+'tree',build)
    candidates = restore(candidates,ids)
    save(tag+'search',candidates)
    choices = {}
    for k in index.ARMS:
        result = pricing.price(models[0],x,q[ids],final[k],rule)
        choices[k] = restore(result,ids)
        save(tag+k,choices[k])
    print('Locked paths, literal votes, prices and commitments for bank',b,flush=True)
    return (x,q,candidates,choices),times,cost


def forecast(lm,data,b,ids,bundle,save):
    x,q,candidates,choices = bundle
    ask = data['ask'][b]
    y = panel.release(data,b)
    p = data['active'][ask]
    targets = p[ids,320:]
    eq(p[:,224:320],q,strict=True)
    eq(p[y>=0,:128],x[y[y>=0]],strict=True)
    known = np.column_stack((p[ids,:128],q[ids]))
    recent = reader.story(lm,q[ids],targets)['cost']
    reads = dict(recent=recent,located=reader.story(lm,known,targets)['cost'])
    for k in index.ARMS:
        choice = {key:values[ids] for key,values in choices[k].items()}
        a,c = reader.predict(lm,x,q[ids],targets,recent,choice,{})
        reads[k+'-full'],reads[k+'-mix'] = a,c
    reads = restore(reads,ids)
    save(f'b{b}-read',reads)
    print('Recorded 32-token costs',b,flush=True)
    return probe.record(ask,y,candidates,choices,reads)


@torch.no_grad()
def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    # Fork CPU-only data workers strictly before creating a GPU context.
    if mode=='preflight':
        prepared = panel.prepare(root)
    torch.cuda.set_per_process_memory_fraction(.14)
    base,models,letters,previous = inputs(root)
    if mode=='preflight':
        return qualify(out,base,models,letters,previous,prepared)
    setup = out/'setup.json'
    cfg = load(setup)
    assert all(base[k]==cfg[k] for k in base)
    assert cfg['origins']==digest(out/'rows.json') and cfg['sources']==digest(out/'sources.npz')
    assert len(cfg['observations'])==10 and all(r['value']==0 for r in cfg['observations'])
    data = read(out/'sources.npz')
    n = len(data['active'])
    assert n==cfg['screen']['n'] and n%512==0
    verify = mode=='verify'
    ids = np.arange(n)[::-1] if verify else np.arange(n)
    raw,timing,work,bundles = {},{},{},[]

    def save(tag,payload):
        raw[tag] = store(out,tag,payload,verify)[0]

    for b in (0,1):
        x = panel.material(data,b)
        q = data['active'][data['ask'][b],224:320].copy()
        bundle,t,c = route(models,x,q,ids,letters,base['rule'],b,save)
        bundles.append(bundle)
        timing[str(b)],work[str(b)] = t,c
    banks = [forecast(models[0],data,b,ids,bundle,save) for b,bundle in enumerate(bundles)]
    table = probe.pair(banks)
    save('paired',table)
    assert pricing.frozen(models)==base['frozen']
    path = out/'timings.json'
    if not verify:
        write(path,timing)
    report = probe.assess(table)
    report.update(raw=raw,setup=digest(setup),timing_sha=digest(path),work=work)
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)
    print('Lexical and tree retrieval',report['decision'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4 and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))

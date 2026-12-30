"""F412. Bounded top-level lookup with one actual continuation read per condition."""
from pathlib import Path
import sys

import numpy as np
import torch

import audit412
import bankread_lookup as bank
import packetbeam_index as idx
import rerank_score as rule
import subword_bankread as prior
import subword_rerank as previous
from subword_common import HERE,bind,digest,load,observations,write
from subword_open import store

SPEC = HERE.parent/'tasks/00400-subword-packetbeam.json'
MODULES = [*previous.MODULES,'beam_index','packetbeam_index','subword_packetbeam',
           'test_subword_packetbeam','audit412']
eq = np.testing.assert_array_equal


def inputs(*folders):
    cfg,pilot,ids,check = previous.inputs(*folders[:-1])
    f410 = folders[-1]
    old = load(f410/'setup.json')
    assert all(old[k]==v for k,v in cfg.items()) and check==old['qualification']
    record = load(f410/'verified.json')
    assert record==load(f410/'scores.json') and record['setup']==digest(f410/'setup.json')
    assert record['decision']=='success' and digest(f410/'results.npz')==record['raw']
    cfg.update(bind(folders[0],SPEC,MODULES))
    cfg.update(f410=digest(f410/'verified.json'))
    return cfg,pilot,ids,check


def qualify(out,cfg,tree,net,pilot,check):
    q = prior.questions(pilot)[0]
    n = len(q)
    wire,full = prior.pilot_wire(tree,'Hybrid',pilot)
    key,query = bank.heads(tree,net,wire,q,'Hybrid')
    ranks = bank.rank(query[:,0],key,bank.WIDTHS[:-1])
    assert check['hit']==(ranks[:,-1,1]<=16).mean()
    assert check['damaged']==(ranks[:,-1,2]<=16).mean()
    reference,_ = rule.shortlist(query[:,0],key,16)
    x,u = key.cpu().numpy(),query[:256,0].contiguous().cpu().numpy()
    tests = {}
    for kind in idx.KINDS:
        layout = idx.build(x,kind)
        expected = audit412.construct(x,kind)
        for lhs,rhs in zip(layout,expected,strict=True):
            eq(lhs,rhs)
        dense,_,_ = idx.search(key,query[:,0],layout,len(layout[0]))
        assert torch.equal(dense,reference)
        for w in idx.WIDTHS:
            short,_,trace = idx.search(key,query[:256,0],layout,w)
            other,seen = audit412.visit(x,u,expected,w)
            eq(short.cpu().numpy(),other)
            assert trace==seen and idx.cost(len(key),w)==audit412.cost(len(key),w)
        top,score,_ = idx.search(key,query[:,0],layout,16)
        positions,selection,_ = idx.choose(net,wire,query[:,1],top,score)
        loc,words,_ = bank.open_path(tree,net,wire,'Hybrid',selection,query)
        eq(loc//4,selection)
        eq(words,full[loc])
        tests[kind] = dict(proxies=idx.cost(len(key),16)[0],
                           packets=idx.cost(len(key),16)[1],
                           panel_hits=int((positions==np.arange(n)[:,None]//4).any(1).sum()))
    assert prior.frozen(tree,net)==(cfg['tree'],cfg['reader'])
    counts = dict(archives=8,pilot=len(pilot),report=8192,dense=n*2,damaged=n,
                  index=2*len(key),cost=6,replay=256*6,read=2*n)
    cfg.update(pilot=tests,observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    write(out/'setup.json',cfg)
    print('F412 qualified',tests,flush=True)


def metrics(loc,words,q,a,unique,dense):
    row,joint = bank.measure(loc,words,q,a,unique)
    hit = np.column_stack([loc==np.arange(len(q)),joint])
    row.update(half=int((loc//4==np.arange(len(q))//4).sum()),
               common=int((dense[:,1]&joint).sum()),gained=int((~dense[:,1]&joint).sum()),
               lost=int((dense[:,1]&~joint).sum()))
    return row,hit


def score(out,tree,net,ids,f398,f405,f410,verify):
    q,a = prior.questions(ids)
    n = len(q)
    unique = bank.classes(q)[1]==1
    at = np.arange(n)
    packet = np.fromfile(f398/'Hybrid.bin',dtype='u1').reshape(-1,192)
    with np.load(f398/'Hybrid-audit.npz') as z:
        full = prior.questions(z['pred'])[1]
    key,query = bank.heads(tree,net,packet,q,'Hybrid')
    with np.load(f405/'Hybrid.npz') as z:
        eq(z['key'],key.cpu().numpy())
        eq(z['query'],query[:,0].contiguous().cpu().numpy())
    # These data enter the evaluation only. Search has no reference list or address input.
    with np.load(f410/'results.npz') as z:
        eq(z['query'],query[:,1].contiguous().cpu().numpy())
        top = z['shortlist'][:,:16]
        loc,words = z['Sum16Address'],z['Sum16Words']
        eq(full[loc],words)
        dense_rows,correct = bank.measure(loc,words,q,a,unique)
        dense = np.column_stack([loc==at,correct])
        dense_rows.update(half=int((loc//4==at//4).sum()))
        assert dense_rows==load(f410/'verified.json')['rows']['Sum16']
    raw,stats,rows,hits,memory = {},{},{},{},{}
    for kind in idx.KINDS:
        layout = idx.build(key.cpu().numpy(),kind)
        memory[kind] = dict(layout=layout[0].nbytes,parents=layout[1].nbytes,
                            keys=key.numel()*key.element_size(),wire=packet.nbytes)
        data = dict(layout=layout[0],parents=layout[1])
        for width in idx.WIDTHS:
            tag = kind+str(width)
            shortlist,score,trace = idx.search(key,query[:,0],layout,width)
            positions,win,child = idx.choose(net,packet,query[:,1],shortlist,score)
            data[tag+'Short'] = positions
            overlap = (positions[:,:,None]==top[:,None]).any(-1)
            comparisons,keys = idx.cost(len(key),width)
            stats[tag] = dict(trace=trace,internal=comparisons,packet=keys,child=32,
                              total=comparisons+keys+32,overlap=int(overlap.sum()),
                              included=int((positions==at[:,None]//4).any(1).sum()))
            choices = [(tag,win)]
            if width==16:
                choices.append((kind+'Child',child))
            for label,chosen in choices:
                loc,words,log = bank.open_path(tree,net,packet,'Hybrid',chosen,query)
                eq(loc//4,chosen)
                eq(full[loc],words)
                data.update({label+'Address':loc,label+'Words':words,label+'Scores':log})
                rows[label],hits[label] = metrics(loc,words,q,a,unique,dense)
                print(label,stats[tag],rows[label],flush=True)
        raw[kind+'.npz'] = store(out,kind,data,verify)
    return dict(rows=rows,search=stats,memory=memory,raw=raw,dense=dense_rows,queries=n,unique=int(unique.sum()),
                **idx.compare(hits,dense,stats['Grouped16']['total']))


@torch.no_grad()
def run(mode,out,*folders):
    torch.set_float32_matmul_precision('highest')
    cfg,pilot,ids,check = inputs(*folders)
    tree,net,_ = prior.models('Hybrid',*folders[2:6])
    assert prior.frozen(tree,net)==(cfg['tree'],cfg['reader'])
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return qualify(out,cfg,tree,net,pilot,check)
    verify = mode=='verify'
    if not verify:
        assert {f.name for f in out.iterdir()}=={'setup.json'}
    setup = load(out/'setup.json')
    assert setup.pop('pilot') and setup.pop('observations') and setup==cfg
    summary = score(out,tree,net,ids,*folders[-3:],verify)
    assert prior.frozen(tree,net)==(cfg['tree'],cfg['reader'])
    result = dict(setup=digest(out/'setup.json'),**summary)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F412',result['decision'],result['checks'],result['paired'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==11 and sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))

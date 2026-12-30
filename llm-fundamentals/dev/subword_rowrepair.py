"""F295. Whole text-table counterfactuals for the frozen F263 reader."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel

from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_tree import Tree
from subword_codec import restore
from subword_integrity import packets,ranks,store,open_packets
import rowrepair_panel as panel

SPEC = HERE.parent/'tasks/00283-subword-rowrepair.json'
MODULES = ['subword_codec','subword_tree','subword_depth','subword_integrity','integrity_panel',
           'audit259','audit263','audit279','rowrepair_panel','subword_rowrepair',
           'audit295','test_subword_rowrepair']
BATCH = 32


def inputs(f257,f259,f263,f292):
    meta = bind(f257,SPEC,MODULES)
    assert '3090' in meta['device']
    for key,path in [('f259',f259),('f263',f263),('f292',f292)]:
        prior,setup = load(path/'verified.json'),load(path/'setup.json')
        assert prior==load(path/'scores.json') and prior['setup']==digest(path/'setup.json')
        for upstream in ('f257','f259','f263'):
            if upstream in meta:
                assert setup[upstream]==meta[upstream]
        for k,h in setup['code'].items():
            if k in meta['code']:
                assert meta['code'][k]==h
        if key=='f292':
            assert prior['decision']=='success'
            for k,h in prior['raw'].items():
                assert digest(path/(k+'.npz'))==h
        else:
            for arm in panel.ARMS:
                assert digest(path/(arm+'.pt'))==prior['updates'][arm]['weights']
                assert digest(path/(arm+'.npz'))==prior['updates'][arm]['raw']
        meta[key] = digest(path/'verified.json')
    return meta,panel.make(f257,f292)


def tables(current,old):
    c,o = [x.double() for x in (current,old)]
    cn,on = [torch.linalg.vector_norm(x,dim=1,keepdim=True) for x in (c,o)]
    assert min(cn.min(),on.min())>0
    options = dict(Current=current.clone(),Old=old.clone(),
                   Norm=(c*(on/cn)).float(),Direction=(o*(cn/on)).float())
    assert list(options)==list(panel.TABLES)
    for tag,x in options.items():
        assert torch.isfinite(x).all() and x.dtype==torch.float32
        norm = on if tag in ('Old','Norm') else cn
        source = c if tag in ('Current','Norm') else o
        torch.testing.assert_close(x.double().norm(dim=1,keepdim=True),norm,atol=0,rtol=1e-7)
        assert F.cosine_similarity(x.double(),source,dim=1).min()>1-1e-12
    return options


def fresh(f259,f263,arm):
    old,source = [torch.load(p/(arm+'.pt'),weights_only=True,map_location='cpu') for p in (f259,f263)]
    model = Tree(arm).eval().requires_grad_(False)
    model.load_state_dict(source)
    text = tables(source['base.table.weight'][:10000],old['base.table.weight'][:10000])
    return model.cuda(),source,{k:v.cuda() for k,v in text.items()}


def install(model,x):
    assert x.shape==(10000,256) and x.dtype==torch.float32
    model.base.table.weight[:10000].copy_(x)


def rollback(model,source,text):
    install(model,text['Current'])
    assert source.keys()==model.state_dict().keys()
    for k,x in model.state_dict().items():
        assert torch.equal(x.cpu(),source[k])


def layout(p):
    """Only the scoring operation needs addresses or target IDs."""
    local,take = np.unique(p['offset'],return_inverse=True)
    goals = p['rows'].ravel()[local]
    count = ((len(p['rows'])+BATCH-1)//BATCH)
    cuts = np.searchsorted(local,np.arange(count+1)*BATCH*64)
    return local%(BATCH*64),goals,take,cuts


def serialize(model,rows):
    padded = np.pad(rows,((0,-len(rows)%BATCH),(0,0)),mode='edge')
    raw = packets(model,padded,3)
    padded.fill(0)
    return {d:raw[d] for d in panel.DEPTHS}


def read(model,wires,addresses):
    """Every slot is opened before gathering the positions used by the reduction."""
    local,goals,take,cuts = addresses
    ix,truth = [torch.as_tensor(x,dtype=torch.long,device='cuda') for x in (local,goals)]
    predictions = []
    for d in panel.DEPTHS:
        raw = wires[d]
        assert np.isfinite(raw.view('<f2')).all()
        packet = restore(raw,'cuda')
        width = BATCH*(8>>d)
        assert len(packet)==width*(len(cuts)-1)
        output,limits = [],[]
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            for i,v in enumerate(packet.split(width)):
                logits = model.descend(v,d)[0].flatten(0,1)
                here = slice(cuts[i],cuts[i+1])
                picked = logits.index_select(0,ix[here])
                result,bounds = ranks(picked,truth[here])
                output.append(result)
                limits.append(bounds)
        assert torch.isfinite(torch.cat(limits)).all()
        values = torch.cat(output).cpu().numpy()[take]
        predictions.append(values)
    return np.stack(predictions).astype('<u2')


def hidden(model,packet,d):
    for level in range(d,0,-1):
        packet = model.expand(packet,level)
    prompts = model.positions.expand(len(packet),-1,-1)
    return model.base.hidden(torch.cat((.32*packet,prompts),dim=1))[:,2:]


def probe(model,source,text,p):
    rows = p['rows'][:BATCH].copy()
    wires = serialize(model,rows)
    originals = {d:open_packets(model,raw,d) for d,raw in wires.items()}
    addresses = layout(dict(rows=rows,offset=np.arange(rows.size)))
    scores = read(model,wires,addresses)
    for k,key in enumerate(panel.DEPTHS):
        np.testing.assert_array_equal(scores[k,:,0],originals[key].ravel())
    for name in panel.TABLES[1:]:
        install(model,text[name])
        trial = serialize(model,rows)
        assert all(not np.array_equal(wires[k],trial[k]) for k in wires)
        rollback(model,source,text)
    rows.fill(0)
    for d,raw in wires.items():
        x = restore(raw,'cuda')
        original = raw.copy()
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            states = hidden(model,x,d)
            base = model.descend(x,d)[0]
        for name,table in text.items():
            install(model,table)
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
                actual = model.descend(x,d)[0]
                assert torch.equal(states,hidden(model,x,d))
                assert torch.equal(actual,F.linear(states,table))
                assert torch.equal(actual,base)==(name=='Current')
            assert np.array_equal(original,raw)
        install(model,text['Current'].roll(1,dims=0))
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
            assert torch.equal(model.descend(x,d)[0],base.roll(1,dims=-1))
        rollback(model,source,text)
        np.testing.assert_array_equal(open_packets(model,raw,d),originals[d])
    np.testing.assert_array_equal(read(model,wires,addresses),scores)


def controls():
    a = torch.tensor([[7,3,3],[3,7,7],[7,3,1]],dtype=torch.bfloat16)
    result,_ = ranks(a,torch.tensor([0,2,2]))
    assert result.tolist()==[[0,1,1],[1,1,2],[0,3,1]]
    cases = dict(leaf=dict(first=dict(regressed=dict(n=880,fixed=220),
                                      primary=dict(fixed=380,damaged=80,n=10000,base=8000)),
                           fresh=dict(primary=dict(fixed=380,damaged=80,n=10000,base=8000)),
                           report=dict(all=dict(n=10000,correct=8950,base=9000))),
                 root=dict(report=dict(all=dict(n=10000,correct=8950,base=9000),
                                       spans=dict(n=1000,correct=480,base=500))))
    assert panel.outcome(cases)['decision']=='success'
    for key in panel.outcome(cases)['checks']:
        phase = cases['leaf']
        if key=='repair':
            v,col = phase['first']['regressed'],'fixed'
        elif key.endswith('gain') or key.endswith('damage'):
            t = key.split('_')[0]
            v,col = phase[t]['primary'],'fixed' if key.endswith('gain') else 'base'
        elif key=='root_exact':
            v,col = cases['root']['report']['spans'],'correct'
        else:
            v,col = cases[key.split('_')[0]]['report']['all'],'correct'
        v[col] -= 1
        assert not panel.outcome(cases)['checks'][key] and panel.outcome(cases)['decision']=='negative'
        v[col] += 1


def preflight(out,p,f259,f263,f292,meta):
    out.mkdir(parents=True,exist_ok=True)
    controls()
    meta.update(archive={},tables={})
    for arm in panel.ARMS:
        model,source,text = fresh(f259,f263,arm)
        probe(model,source,text,p)
        meta['tables'][arm] = {name:fingerprint(x.cpu().numpy()) for name,x in text.items()}
        full = read(model,serialize(model,p['rows']),layout(p))
        meta['archive'][arm] = panel.matches(p,f263,f292,arm,full[:,:,0])
        panel.subsets(p,f292,arm)
        print(arm,'F263 agreement',meta['archive'][arm])
    sizes = dict(sources=4,markers=13995,report=131072,archive=4,isolation=8,permutation=2,
                 ranks=3,verdict=8,tables=8)
    meta['observations'] = observations(SPEC,{k:(0,n) for k,n in sizes.items()})
    write(out/'setup.json',meta)


def execute(model,source,text,p):
    data,hashes = {},{}
    indices = layout(p)
    for name,table in text.items():
        install(model,table)
        raw = serialize(model,p['rows'])
        hashes[name] = {}
        for d,wire in raw.items():
            hashes[name][str(d)] = fingerprint(wire)
            data[f'wire{name}{d}'] = wire[:BATCH*(8>>d)].copy()
        for label,(enc,dec) in panel.CASES.items():
            if enc==name:
                install(model,text[dec])
                data[label] = read(model,raw,indices)
        assert hashes[name]=={str(d):fingerprint(wire) for d,wire in raw.items()}
        rollback(model,source,text)
        print('finished input',name,flush=True)
    return data,hashes


@torch.no_grad()
def main(mode,out,f257,f259,f263,f292):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    meta,p = inputs(f257,f259,f263,f292)
    if mode=='preflight':
        return preflight(out,p,f259,f263,f292,meta)
    prior = load(out/'setup.json')
    tables_hash = prior.pop('tables')
    archive = prior.pop('archive')
    assert prior.pop('observations') and meta==prior
    verify = mode=='verify'
    raw = dict(panel=store(out,'panel',p,verify))
    streams,arms,examples = {},{},{}
    for arm in panel.ARMS:
        model,source,text = fresh(f259,f263,arm)
        assert tables_hash[arm]=={k:fingerprint(x.cpu().numpy()) for k,x in text.items()}
        data,streams[arm] = execute(model,source,text,p)
        raw[arm] = store(out,arm,data,verify)
        base = data['Current'][:,:,0]
        assert panel.matches(p,f263,f292,arm,base)==archive[arm]
        groups = panel.subsets(p,f292,arm)
        stats = arms[arm] = {k:panel.measure(p,groups,base,data[k]) for k in panel.CASES}
        examples[arm] = panel.examples(p,f257,base,data['OldBoth'][:,:,0])
        print(arm,stats['OldBoth']['checks'])
    result = dict(setup=digest(out/'setup.json'),raw=raw,arms=arms,streams=streams,
                  examples=examples,decision=arms['Mean']['OldBoth']['decision'])
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print(result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    main(sys.argv[1],*map(Path,sys.argv[2:]))

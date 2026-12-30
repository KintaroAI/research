"""F434. Predict with unchanged F428 listeners, mapping only the stored earlier mean."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import lexmap_match as match
import lexmap_score as test
import listener_adapter as bridge
import peer_protocol as peer
import subword_peer as prior
from listener_score import bits
from subword_common import HERE, bind, digest, fingerprint, load, observations, write
from subword_countwords import store
from subword_open import reader

SPEC = HERE.parent/'tasks/00422-subword-lexmap.json'
MODULES = prior.MODULES + ['subword_lexmap','lexmap_match','lexmap_score','audit434',
                           'test_subword_lexmap','keymap_probe','keydrift_probe','shortcut_probe']


def sources(root):
    before,p,readers,writers,x,y,arc = prior.sources(root)
    q = p[428] = root/'exp_00428/001_peer'
    c,s,gate = [load(q/(k+'.json')) for k in ('setup','verified','qualification')]
    assert c.pop('observations') and before==c
    assert s==load(q/'scores.json') and s['frozen']=='negative'
    assert s['setup']==digest(q/'setup.json') and s['gate']==digest(q/'qualification.json')
    assert s['reader']['weights']==digest(q/'terminal.pt') and gate['passed']
    for key,h in s['raw'].items():
        assert h==digest(q/(key+'.npz'))
    readers['B'] = reader('Dense',q,None,None).requires_grad_(False)
    prior.immutable(before,readers,writers,gate['B'])
    adapters = {'A':prior.load_adapter(readers['A'],p[418]/'Pool.pt'),
                'B':prior.load_adapter(readers['B'],q/'BB.pt')}
    assert digest(q/'BB.pt')==s['training']['BB']['weights']
    cfg = bind(p[257],SPEC,MODULES)
    cfg.update(f428=digest(q/'verified.json'),f418=before['f418'],report=fingerprint(arc['report']),
               models=dict(A=before['A'],B=gate['B']),
               adapters={k:bridge.state(v) for k,v in adapters.items()})
    assert cfg['adapters']['A']==load(p[418]/'verified.json')['training']['Pool']['final']
    assert cfg['adapters']['B']==s['training']['BB']['final']
    return cfg,p,readers,adapters,x,y,arc['report'],gate,s


def forecast(lm,adapter,wire,y):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        prefix = torch.cat([adapter(v) for v in wire.split(256)])
    record = bridge.score(lm,prefix,y[:,16:])
    return {'direct_'+k:v for k,v in record.items()},bits(record)


def mapped(wire,matrix):
    assert wire.dtype==torch.float16 and matrix.shape==(257,256)
    assert matrix.dtype==np.float64 and matrix.nbytes==526336
    z = wire.clone()
    z[:,0] = torch.from_numpy(match.apply(wire[:,0].cpu().numpy(),matrix).astype('f2'))
    assert torch.equal(z[:,1],wire[:,1]) and torch.isfinite(z).all()
    return z


def causal(lm,adapter,wire,y):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        prefix = adapter(wire[:256])
        ids = y[:256,16:24]
        true = bridge.predict(lm,prefix,ids)
        other = bridge.predict(lm,prefix,(ids+137)%10000)
        assert torch.equal(true[:,0],other[:,0])
        assert (true[:,1]!=other[:,1]).any(1).all()


def inputs(k,p,readers,x,y,gate,s):
    a,b = k
    lm = readers[b]
    scale = torch.tensor(gate['scale'][k],device='cuda')
    assert torch.equal(scale,peer.factor(k,readers,{},x[:4096,:16])) and scale[1]==1.
    wire = peer.pack(k,readers,{},y[:,:16],scale)
    native = peer.pack(b+b,readers,{},y[:,:16],torch.ones_like(scale))
    assert fingerprint(wire.cpu().numpy())==s['wires'][k]
    expected = (s['wires']['BB'] if b=='B'
                else load(p[418]/'setup.json')['report']['Pool']['wire'])
    assert fingerprint(native.cpu().numpy())==expected
    assert torch.equal(wire[:,1],native[:,1]) and torch.equal(wire[:,1],lm.table(y[:,15]).half())
    source = readers[a].table.weight[:10000].cpu().numpy().astype('f8')*scale[0].item()
    recipient = lm.table.weight[:10000].cpu().numpy().astype('f8')
    return wire,native,source,recipient


def replay(k,p,lm,adapter,wire,native,y,s):
    b = k[-1]
    refs = {}
    for label,name,table in [('Own',b+b,native),('Swap','Swap'+b,wire),('Adapted',k,None)]:
        path = p[418]/'Pool.npz' if name=='AA' else p[428]/(name+'.npz')
        with np.load(path) as z:
            if table is not None:
                payload,refs[label] = forecast(lm,adapter,table,y)
                for key,v in payload.items():
                    np.testing.assert_array_equal(v,z[key],strict=True)
            else:
                refs[label] = bits(dict(total=z['direct_total'],chosen=z['direct_chosen']))
        assert abs(refs[label][:,:8].mean()-s['summary'][name]['immediate'])<1e-10
    assert (refs['Swap'][:,:8]-refs['Own'][:,:8]).mean()>.1
    return refs


def qualify(lm,adapter,wire,y,source,recipient,ids):
    subset = source[y[:256,:15].cpu().numpy()]
    w = match.solve('Ridge',source[ids[:2048]],recipient[ids[:2048]])
    np.testing.assert_allclose(match.apply(subset,w).mean(1),match.apply(subset.mean(1),w),
                               atol=1e-12,rtol=0)
    table = mapped(wire,w)
    assert not torch.equal(table[:,0],wire[:,0])
    causal(lm,adapter,table,y)


def checks():
    match.isometry()
    test.bounds()
    known = match.rank(np.eye(3),np.eye(3)[[1,0,0,2]],np.array([2,3,3]))
    np.testing.assert_array_equal(known['rank'],[2,4,1])
    np.testing.assert_array_equal(known['winner'],[1,0,3])


@torch.no_grad()
def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    cfg,p,readers,adapters,x,y,report,gate,s = sources(root)
    ids,src,tgt = match.plan()
    excluded = ~np.isin(report[:,:15],ids[:2048]).any(1)
    assert excluded.sum()==391 and len(excluded)==8192
    cfg.update(ids=fingerprint(ids),excluded=fingerprint(excluded))
    setup = out/'setup.json'
    preflight,verify = mode=='preflight',mode=='verify'
    if preflight:
        checks()
    else:
        c = load(setup)
        assert c.pop('observations') and c==cfg
    raw,summary,history = {},{},{}
    for k in ('AB','BA'):
        b = k[-1]
        lm,adapter = readers[b],adapters[b]
        wire,native,source,target = inputs(k,p,readers,x,y,gate,s)
        costs = replay(k,p,lm,adapter,wire,native,y,s)
        print(k,'verified native and unchanged frozen swaps')
        # No lexical IDs or paired rows reach the shape-based matcher.
        fits = match.unpaired(source[src],target[tgt])
        assert len(fits)==5 and min(len(v[0]) for v in fits)>=257
        if preflight:
            qualify(lm,adapter,wire,y,source,target,ids)
            print(k,'first forecast isolated, support qualified')
            continue
        history[k],data = [],{}
        for j,(i1,i2,mat) in enumerate(fits):
            data['pair'+str(j)] = np.column_stack([src[i1],tgt[i2]])
            data['map'+str(j)] = mat
            history[k].append(dict(pairs=len(i1),correct=int((src[i1]==tgt[i2]).sum())))
        raw[k] = store(out,k,data,verify)[0]
        constant = np.zeros((257,256))
        constant[-1] = target[x[:4096,:15].cpu().numpy()].mean((0,1))
        matrices = dict(Shape=fits[0][2],Refine=fits[-1][2],Constant=constant,
                        Shift=match.solve('Shift',source[src],target[tgt]))
        matrices.update(match.dictionary(source[ids],target[ids]))
        held = ids[2048:]
        truth = np.argsort(tgt)[held]
        lexical = {}
        # Include the unmodified embedding as a lexical reference.
        choices = match.rank(source[held],target[tgt],truth)
        lexical['Swap'] = choices['rank']
        raw[k+'Swap'] = store(out,k+'Swap',choices,verify)[0]
        for name,matrix in matrices.items():
            table = mapped(wire,matrix)
            payload,costs[name] = forecast(lm,adapter,table,y)
            payload.update(matrix=matrix)
            mapped_rows = match.apply(source[held],matrix)
            choices = match.rank(mapped_rows,target[tgt],truth)
            lexical[name] = choices['rank']
            payload.update(choices)
            raw[k+name] = store(out,k+name,payload,verify)[0]
            print(k,name,'immediate bits',costs[name][:,:8].mean(),
                  'lexical',(choices['rank']==1).mean())
        summary[k] = test.assess(costs,lexical,excluded)
    for key in readers:
        assert bridge.state(readers[key])==cfg['models'][key]
        assert bridge.state(adapters[key])==cfg['adapters'][key]
        assert all(v.grad is None and not v.requires_grad for m in (readers[key],adapters[key])
                   for v in m.parameters())
    if preflight:
        counts = dict(stories=len(report),labels=2048,words=len(ids[2048:]),disjoint=int(excluded.sum()),
                      original=4,known=1024,wrong=1024,shape=10,scores=3,commutes=256,first=256)
        cfg['observations'] = observations(SPEC,{k:(0,n) for k,n in counts.items()})
        print('Both listeners and lexical controls qualified')
        return write(setup,cfg)
    verdicts = {k:test.both(a['decision'],summary['BA'][k]['decision'])
                for k,a in summary['AB'].items() if 'decision' in a}
    record = dict(summary=summary,history=history,raw=raw,setup=digest(setup),
                  matrix=526336,decisions=verdicts,decision=verdicts['Ridge2048'])
    if verify:
        assert record==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),record)
    print('Primary',record['decision'],'all',verdicts)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))

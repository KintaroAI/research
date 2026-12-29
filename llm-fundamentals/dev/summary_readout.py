"""F197. Read each source or reconstructed state without seeing another slot."""
from collections import Counter
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from crossed_graph import digest, write
import latent_codec as codec
import search_routes as audit
import summary_source as common

SPEC = common.SPECS/'00185-summary-readout.json'
WORDS = ('big cat.', 'red cat.', 'big dog.', 'red dog.', 'new cat.', 'new dog.')
FAILURES = ('big cat.', 'new dog.')
STEPS = 1000


def endings(cache, name, first, rows):
    return np.fromfile(cache/(name+'.bin'), 'u1', offset=first*common.T,
                       count=rows*common.T).reshape(rows*64, 128)


def versions(text):
    """Retain each prefix unchanged. No condition markers enter the source."""
    yield 'natural', text
    for phrase in WORDS:
        x = text.copy()
        x[:, -8:] = np.frombuffer(phrase.encode(), 'u1')
        yield phrase, x


@torch.no_grad()
def read(models, x):
    src, first, recipient, mu, scale = models
    tokens = torch.as_tensor(x, device='cuda')
    h = torch.cat([codec.lower(src, y)[:, -8:].contiguous() for y in tokens.split(64)])
    states = (h-mu)/scale
    msgs = [first.encode(g) for g in states.split(1024)]
    decoded = torch.cat([first.decoder(m) for m in msgs])
    direct = torch.cat([recipient(m) for m in msgs])
    assert all(z.isfinite().all() for z in (states, decoded, direct))
    return states, decoded, tokens[:, -8:].long(), direct.argmax(-1).byte()


def probe():
    torch.manual_seed(1971)
    return nn.Sequential(nn.LayerNorm(256), nn.Linear(256,256), nn.GELU(), nn.Linear(256,256))


@torch.no_grad()
def predict(m, x):
    logits = m(x)
    assert logits.isfinite().all()
    return logits.argmax(-1).byte()


def fit(train, y, valid, target, path):
    m = probe().cuda()
    before = m[-1].weight.detach().clone()
    opt = torch.optim.AdamW(m.parameters(), lr=.001, weight_decay=.01, betas=(.9,.95), fused=True)
    ids = torch.randint(len(train), (STEPS,128), generator=torch.Generator().manual_seed(1970))
    index = ids.cuda()
    trace = {}
    history = torch.empty((STEPS,2), device='cuda')
    for i in range(STEPS+1):
        if i:
            batch = index[i-1]
            opt.zero_grad(set_to_none=True)
            phase = max(0., (i-50)/(STEPS-50))
            opt.param_groups[0]['lr'] = .001*min(1., i/50)*(.55+.45*math.cos(math.pi*phase))
            logits = m(train.index_select(0,batch))
            loss = F.cross_entropy(logits.flatten(0,1), y.index_select(0,batch).flatten())
            loss.backward()
            norm = nn.utils.clip_grad_norm_(m.parameters(), 1.)
            opt.step()
            history[i-1] = torch.stack([loss.detach(),norm])
        if i in (0,250,500,1000):
            assert history[:i].isfinite().all()
            if i:
                assert all(int(opt.state[p]['step']) == i and p.grad.isfinite().all() for p in m.parameters())
            trace[str(i)] = float((predict(m, valid)==target).float().mean())
            print(path.stem, i, trace[str(i)], flush=True)
    movement = float(abs(before-m[-1].weight.detach()).max())
    torch.save(dict(weights=m.state_dict(), trace=trace, history=history.cpu(),
                    movement=movement, index=ids), path)


def restore(path, valid, target):
    m = probe().cuda().eval().requires_grad_(False)
    ckpt = torch.load(path, weights_only=True, map_location='cpu')
    m.load_state_dict(ckpt['weights'])
    assert ckpt['history'].shape == (STEPS,2) and ckpt['history'].isfinite().all()
    assert ckpt['movement'] > 1e-5
    assert float((predict(m,valid)==target).float().mean()) == ckpt['trace'][str(STEPS)]
    return m, ckpt


def summarize(pred, gold):
    assert pred.shape == gold.shape and gold.shape[1] == 8 and len(gold)
    match = pred == gold
    counts = Counter(map(bytes, pred))
    return dict(byte=float(match.mean()), exact=float(match.all(1).mean()),
                complete=int(match.all(1).sum()), n=len(pred),
                slot_errors=(~match).sum(0).tolist(),
                top=[[repr(k),int(v)] for k,v in counts.most_common(4)])


def qualify(raw, cases, reference, fitted):
    initial_a, initial_b = probe(), probe()
    assert all(torch.equal(a,b) for a,b in zip(initial_a.parameters(),initial_b.parameters(),strict=True))
    natural = cases['natural']
    data = {}
    refs, exact, isolation = [], [], []
    for name, (states, decoded, labels, original) in cases.items():
        pred = predict(raw, states)
        values = summarize(pred.cpu().numpy(), labels.cpu().numpy())
        assert values['byte'] == float((pred==labels).double().mean())
        assert values['exact'] == float((pred==labels).all(1).double().mean())
        data[name] = dict(raw=values, recipient=summarize(original.cpu().numpy(),labels.cpu().numpy()))
        if name in WORDS:
            exact.append(values['exact'])
            refs.append(abs(data[name]['recipient']['complete']-reference[name]['exact'])/len(labels))
    with torch.no_grad():
        for x in natural[:2]:
            alt = x.clone()
            alt[1:] = alt[1:]+1.25*x[:-1]
            isolation.append(float(abs(raw(x)[0]-raw(alt)[0]).max()))
    rate = data['natural']['raw']['byte']
    shifted = float((predict(raw,natural[0]).roll(1,1)==natural[2]).float().mean())
    checks = {
        ('errors','identity'):(0,3), ('max','reference'):(max(refs),len(refs)),
        ('min','source'):(min(exact),len(exact)), ('min','natural'):(rate,natural[2].numel()),
        ('min','roll'):(rate-shifted,natural[2].numel()),
        ('min','movement'):(fitted['movement'],1), ('errors','starts'):(0,2),
        ('max','isolation'):(max(isolation),len(isolation)), ('errors','scoring'):(0,len(cases))}
    print('admission', checks, flush=True)
    return dict(validation=data, observations=common.observations(SPEC,checks))


def decision(results):
    natural = results['natural']['Raw']
    raw = [results[w]['Raw']['exact'] for w in WORDS]
    replacement = [results[w]['Restored']['exact'] for w in WORDS]
    gain = [results[w]['Restored']['exact']-results[w]['Recipient']['exact'] for w in FAILURES]
    qualified = min(raw)>=.75 and natural['byte']>=.95
    passed = min(replacement)>=.75 and min(gain)>=.2
    result = 'inconclusive' if not qualified else ('success' if passed else 'negative')
    return dict(decision=result, source_qualified=qualified, minimum=min(replacement), gains=gain)


def main(mode,out,cache,archive,prior,trained,phrases):
    info,models = common.load(SPEC,__file__,cache,archive,prior,trained,phrases)
    out.mkdir(parents=True,exist_ok=True)
    gate = out/'setup.json'
    source,restored = out/'Raw.pt',out/'Restored.pt'
    validation = endings(cache,'validation',2,16)
    report = endings(cache,'report',368,16)
    train = endings(cache,'train',128,128)
    # Entire source files were verified above. Compare blocks of 8192 bytes too.
    assert len({bytes(row) for data in (train,validation,report)
                for row in data.reshape(-1,common.T)}) == 160
    if mode=='preflight':
        cases = {k:read(models,x) for k,x in versions(validation)}
        raw,_,y,_ = read(models,train)
        valid,_,target,_ = cases['natural']
        fit(raw,y,valid,target,source)
        m,saved = restore(source,valid,target)
        proof = qualify(m,cases,audit.load(phrases/'direct.json'),saved)
        write(gate,dict(info,raw_checkpoint=digest(source),**proof))
        return
    verify = mode=='verify'
    setup = audit.load(gate)
    assert mode in ('run','verify') and all(setup[k]==v for k,v in info.items())
    assert setup['raw_checkpoint']==digest(source)
    valraw,valdec,target,_ = read(models,validation)
    a,ca = restore(source,valraw,target)
    if not verify:
        _,dec,y,_ = read(models,train)
        fit(dec,y,valdec,target,restored)
    b,cb = restore(restored,valdec,target)
    assert torch.equal(ca['index'],cb['index'])
    results,arrays = {},{}
    for i,(name,x) in enumerate(versions(report)):
        raw,dec,y,recipient = read(models,x)
        rows = dict(Raw=predict(a,raw), Restored=predict(b,dec), Recipient=recipient,
                    RawOnRestored=predict(a,dec), RestoredOnRaw=predict(b,raw))
        gold = y.byte().cpu().numpy()
        arrays[f'{i}_gold'] = gold
        parsed = {k:v.cpu().numpy() for k,v in rows.items()}
        results[name] = {k:summarize(v,gold) for k,v in parsed.items()}
        for k,v in parsed.items():
            arrays[f'{i}_{k}'] = v
        print(name,'exact', {k:v['complete'] for k,v in results[name].items()},flush=True)
    obj = dict(setup=digest(gate),raw=digest(source),restored=digest(restored),
               parameters=sum(p.numel() for p in a.parameters()),trace=[ca['trace'],cb['trace']],
               rows=common.persist(out/'readouts.npz',arrays,verify), results=results, **decision(results))
    common.done(out,obj,verify)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))

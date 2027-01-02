"""F668. Supplied frozen root, direct supervised readout versus strict decoding."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from subword_codec import payload, restore
from subword_tree import Tree

from . import panel
from .common import (LENGTHS, Readout, answers, classify, configure, decision, dump, gate,
                     known, objective, sha, stats, targets, undo)

SEED = 668
DIGESTS = ('f8d5735055445f4eced8a22b64626d4e7b089de2ae1306f11b94eaf13e72f1a4',
           '6805faed79edd0cbdc8d35b23443c6522f6e1ae85cd9176535e65c8eec00c097',
           'c8920645e429ab80c90d7e203ab6d5ee639a25b2400b9d371161d3a461f40c52')


def assets(base):
    tok = base/'exp_00257/001_corpus'
    model = base/'exp_00263/001_recursive/Mean.pt'
    assert tuple(map(sha,(tok/'pieces.json',tok/'tokenizer.json',model))) == DIGESTS
    return tok, model


def load(model):
    m = Tree('Mean')
    m.load_state_dict(torch.load(model,map_location='cpu',weights_only=True))
    return m.cuda().eval().requires_grad_(False)


@torch.no_grad()
def transmit(m, x, decode=True):
    # Reconstruct only after the two FP16 vectors crossed the byte boundary.
    k = x.shape[1]
    d = LENGTHS.index(k)
    roots, words = [], []
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(x),2048):
            ids = targets(x[i:i+2048])
            r = m.encode(ids.reshape(-1,8))
            for j in range(1,d+1):
                r = m.merge(r,j)
            wire = payload(r.cpu().numpy())
            stored = restore(wire,'cuda')
            assert torch.equal(stored,r) and torch.isfinite(stored).all()
            roots.append(wire.view('<f2').reshape(-1,2,256))
            if decode:
                logits,_ = m.descend(stored,d)
                words.append(logits.argmax(-1).view(-1,k).cpu().numpy().astype('i2'))
                del logits
    values = dict(root=np.concatenate(roots))
    if decode:
        values['decoded'] = np.concatenate(words)
    return values


def check(base,out,spec):
    out.mkdir(exist_ok=False,parents=True)
    tok, model = assets(base)
    info = configure(SEED)
    m = load(model)
    groups = [set(panel.pairs(s)) for s in ('train','study','confirm')]
    assert [len(g) for g in groups]==[320,96,80]
    assert len(set.union(*groups))==496
    obs = [('verified','assets',3,1),('separate','pairs',496,1)]
    details = {}
    for k in LENGTHS:
        a = panel.rows('study',k,tok)
        assert len(a['x']) == 96*8*16*(k//8)
        assert np.array_equal(panel.parse(a['x'],tok),a['y'])
        # Traverse every location and template on actual stored messages.
        indices = np.concatenate([np.where((a['pos']==p)&(a['family']==f))[0][:8]
                                  for p in range(k//8) for f in range(4)])
        x = a['x'][indices]
        r = transmit(m,x)
        assert np.all(np.any(r['root'][::2]!=r['root'][1::2],axis=(1,2)))
        details[k] = dict(n=len(x), tokens_exact=float((r['decoded']==x).mean()))
        obs.append(('roundtrip',str(k),len(x),1))
    y = a['y']
    codes = known(y[:1024])
    idx = np.arange(len(codes))
    for label,order in [('roles',idx),('permuted',idx^1),('mention',idx^((idx%4)>=2))]:
        correctness = classify(y[:len(idx)],undo(codes[order]))['exact']
        obs.append(('exact',label,len(idx),correctness.mean()))
    truth = np.tile([1,2,3],(4,1))
    damage = np.array([[1,2,3],[3,2,1],[-1]*3,[1,5,3]])
    assert np.array_equal(np.stack(list(classify(truth,damage).values())),np.eye(4))
    obs.append(('correct','fixture',4,1))
    dump(out/'setup.json',dict(config=info,assets=DIGESTS,details=details))
    gate(out,spec,obs)


def cache(base,out):
    tok, model = assets(base)
    configure(SEED)
    m = load(model)
    t = time.monotonic()
    for split in ('train','study'):
        for k in LENGTHS:
            file = out/f'{split}{k}.npz'
            assert not file.exists()
            a = panel.rows(split,k,tok)
            assert np.array_equal(panel.parse(a['x'],tok),a['y'])
            stored = transmit(m,a['x'],split=='study')
            np.savez(file,**a,**stored)
            print(file.name,len(a['y']),round(time.monotonic()-t,1),sha(file))


def data(folder,prefix):
    result = {}
    for k in LENGTHS:
        with np.load(folder/f'{prefix}{k}.npz') as x:
            result[k] = {s:x[s] for s in x.files}
    return result


@torch.no_grad()
def predict(net,v):
    return torch.cat([answers(net(x)) for x in v.split(4096)]).cpu().numpy()


def train(train_set, study, control=False):
    configure(SEED)
    net = Readout().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.001,fused=True)
    values = lambda row: torch.as_tensor(known(row['y']) if control else row['root'],
                                        device='cuda',dtype=torch.float32)
    x = torch.cat([values(row) for row in train_set.values()])
    y = targets(np.concatenate([row['y'] for row in train_set.values()]))
    tests = {k:values(row) for k,row in study.items()}
    trace = {}
    for step in range(1,501 if control else 8001):
        idx = torch.randint(len(x),(256,),device=x.device)
        opt.zero_grad(set_to_none=True)
        loss = objective(net(x[idx]),y[idx])
        loss.backward()
        opt.step()
        if step in (500,2000,8000):
            pred = {k:predict(net,v) for k,v in tests.items()}
            hits = {k:float((pred[k]==row['y']).all(1).mean()) for k,row in study.items()}
            trace[step] = dict(exact=hits,last_loss=loss.item())
            print('control' if control else 'direct',step,trace[step])
            if control:
                assert min(hits.values())>=.99
    return net,trace,pred


def fit(base,out):
    tok,_ = assets(base)
    study = data(out,'study')
    train_set = data(out,'train')
    _,control,_ = train(train_set,study,True)
    net,trace,pred = train(train_set,study)
    dump(out/'training.json',dict(control=control,direct=trace,
                                  parameters=sum(x.numel() for x in net.parameters())))
    torch.save(net.state_dict(),out/'direct.pt')
    results = {}
    rng = np.random.default_rng(SEED)
    for k,row in study.items():
        p = pred[k]
        decoded = panel.parse(row['decoded'],tok)
        arms = dict(direct=p,rule=decoded,shuffle=p[rng.permutation(len(p))],
                    reverse=p[np.arange(len(p))^1])
        np.savez(out/f'answers{k}.npz',**arms)
        results[str(k)] = {name:stats(row,v,k) for name,v in arms.items()}
    dump(out/'results.json',results)
    dump(out/'decision.json',{key:decision(results,key) for key in arms})


def main(cmd,base,out,spec):
    if cmd=='check':
        return check(base,out,spec)
    assert sha(spec)==json.loads((out/'qualification.json').read_text())['spec_sha256']
    if cmd=='cache':
        return cache(base,out)
    if cmd=='fit':
        return fit(base,out)
    assert cmd=='audit'
    from .audit import audit
    configure(SEED)
    tok,_ = assets(base)
    net = Readout().cuda().eval()
    net.load_state_dict(torch.load(out/'direct.pt',map_location='cpu',weights_only=True))
    for k,row in data(out,'study').items():
        orig = np.load(out/f'answers{k}.npz')['direct']
        assert np.array_equal(predict(net,torch.tensor(row['root'],device='cuda').float()),orig)
    audit(out,tok)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))

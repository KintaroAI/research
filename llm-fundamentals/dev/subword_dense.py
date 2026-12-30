"""F258. One pass over subword TinyStories, then open paired name checks."""
import copy
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

from subword_common import (Step, bind, cosine, digest, fingerprint, HERE, load,
                            observations, stream, vector, write)
from subword_model import Reader, WORDS

SEED, BATCH, LENGTH = 2581, 8, 1024
SPEC = HERE.parent/'tasks/00246-subword-dense.json'


def objective(model, batch):
    logits = model(batch[:, :-1])
    return (F.cross_entropy(logits.float().flatten(0, 1), batch[:, 1:].flatten()),)


def batches(ids):
    return ids.unfold(0, LENGTH+1, LENGTH)


def schedule(length):
    total = (length-1)//(BATCH*LENGTH)
    order = np.random.default_rng(SEED).permutation((length-1)//LENGTH)
    return order[:total*BATCH].reshape(-1,BATCH), cosine(total, 1000, .0005)


def sample(f257, split, count):
    data = stream(f257,split)[:count*LENGTH+1].astype('i8')
    return batches(torch.as_tensor(data, device='cuda'))


@torch.no_grad()
def text_scores(model, rows, replay=False):
    costs, pred = [], []
    for xy in rows.split(BATCH):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(xy[:, :-1]).float()
        target = xy[:, 1:]
        pred.append(logits.argmax(-1))
        costs.append(passage_loss(logits,target,replay))
    return torch.cat(costs).cpu().numpy(), torch.cat(pred).cpu().numpy()


def passage_loss(logits,target,replay):
    """Report in bits. Avoid a long FP32 reduction down the channel axis."""
    z = logits.flatten(0,1).double()
    y = target.flatten()
    if replay:
        chosen = z.gather(-1,y[:,None]).squeeze(-1)
        cost = z.logsumexp(-1)-chosen
    else:
        cost = F.cross_entropy(z,y,reduction='none')
    return cost.reshape_as(target)/math.log(2)


def analytic():
    y = torch.zeros((BATCH,LENGTH),device='cuda',dtype=torch.long)
    z = torch.zeros((BATCH,LENGTH,WORDS),device='cuda')
    z[::2,:,0] = 12.5
    expected = torch.full_like(y,math.log2(WORDS),dtype=torch.float64)
    expected[::2] = math.log1p((WORDS-1)*math.exp(-12.5))/math.log(2)
    return max((passage_loss(z,y,r)-expected).abs().max().item() for r in (False,True))


def preflight(out, f257, setup, pilots, cases):
    import subword_pairs as pairs
    model = Reader().cuda()
    xy = sample(f257,'validation',2*BATCH)
    raw = stream(f257,'validation')[:BATCH*LENGTH+1]
    assert np.array_equal(xy[:BATCH, :-1].cpu().numpy().ravel(),raw[:-1])
    assert np.array_equal(xy[:BATCH, 1:].cpu().numpy().ravel(),raw[1:])
    with torch.no_grad():
        h = model.hidden(model.table(xy[:1,:16]))
        assert torch.equal(model.read(h), h @ model.table.weight[:WORDS].T)
    metrics = pairs.checks(model,pilots,cases)
    before = vector(model)
    reserved = model.table.weight[WORDS:].detach().clone()
    eager = copy.deepcopy(model)
    graph = Step(model,xy[:BATCH],objective)
    other = Step(eager,xy[:BATCH],objective,False)
    assert torch.equal(vector(model),before)
    for sub, lr in zip(xy.split(BATCH),[0.,.00005],strict=True):
        rate = torch.tensor(lr,device='cuda')
        y = graph(sub,rate)
        y2 = other(sub,rate)
        assert torch.isfinite(y).all() and y[1]>0
        assert torch.allclose(y,y2,rtol=1e-4,atol=1e-4)
        assert torch.equal(vector(model),before) == (lr == 0)
    assert all(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
    values = dict(passage=(analytic(),8192),packed=(0,3),shift=(0,BATCH*LENGTH),update=(0,2),
                  eager=((vector(model)-vector(eager)).abs().max().item(),1),
                  reserved=((model.table.weight[WORDS:]-reserved).abs().max().item(),4098))
    for label,count in zip(('names','oracle','future','visible','same','reduce'),
                           (528,528,16,16,16,64),strict=True):
        values[label] = metrics[label], count
    setup.update(observations=observations(SPEC,values))
    print(setup['observations'])
    write(out/'setup.json',setup)


def train(out, f257):
    model = Reader().cuda()
    initial = model.table.weight[WORDS:].detach().clone()
    ids = stream(f257,'train')
    order, rates = schedule(len(ids))
    val = sample(f257,'validation',32)
    seqs = batches(torch.tensor(np.asarray(ids),device='cuda',dtype=torch.int32))
    order_gpu = torch.tensor(order,device='cuda')
    rates_gpu = torch.tensor(rates,device='cuda')
    batch = lambda i: seqs[order_gpu[i]].long()
    step = Step(model,batch(0),objective)
    count = len(order)
    print(count,'updates with',count*LENGTH*BATCH,'targets')
    log = torch.empty(count,2,device='cuda')
    history = {}
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(count+1):
        if i:
            log[i-1].copy_(step(batch(i-1),rates_gpu[i-1]))
        if i and (i%100==0 or i==count):
            chunk = log[max(0,i-100):i]
            assert torch.isfinite(chunk).all()
            if i%1000==0 or i in (100,count):
                print(i, 'updates, nats, norm', chunk.mean(0).tolist(), 'elapsed',time.monotonic()-start)
        if i in (0,500,2000,5000,10000,20000,count):
            bits = text_scores(model,val)[0].mean(dtype='f8').item()
            assert math.isfinite(bits) and (i != 2000 or bits <= math.log2(WORDS))
            assert torch.equal(model.table.weight[WORDS:],initial)
            history[str(i)] = bits
            print('validation', i, bits, 'bits',time.monotonic()-start)
    elapsed = time.monotonic()-start
    np.savez(out/'updates.npz', order=order,rates=rates,log=log.cpu().numpy())
    torch.save(model.state_dict(),out/'terminal.pt')
    return model, dict(seconds=elapsed,validation=history,steps=count,
                       parameters=vector(model).numel(),weights=digest(out/'terminal.pt'),
                       log=digest(out/'updates.npz'),setup=digest(out/'setup.json'))


def assess(out,f257,cases,model,training,replay):
    import subword_pairs as pairs
    test = sample(f257,'report',256)
    cost, preds = text_scores(model,test,replay)
    scores = pairs.evaluate(model,cases,replay=replay)
    if replay:
        old = np.load(out/'predictions.npz')
        assert np.array_equal(old['predictions'],preds)
        compare = dict(tokens=float(abs(old['cost']-cost).max()),
                       spellings=float(abs(scores-old['scores']).max()))
        assert max(compare.values())<=1e-5, compare
        print('maximum differences',compare)
        write(out/'agreement.json',compare)
        cost,scores = old['cost'],old['scores']
    else:
        np.savez(out/'predictions.npz',cost=cost,predictions=preds,scores=scores)
        write(out/'rows.json',cases[0])
    assert cases[0] == load(out/'rows.json')
    names = pairs.summary(cases[0],scores)
    counts = np.array(load(f257/'verified.json')['splits']['train']['frequencies'])+1
    lens = np.array([len(bytes.fromhex(x)) for x in load(f257/'pieces.json')])
    targets = test[:,1:].cpu().numpy()
    uni = -np.log2(counts/counts.sum())[targets]
    total = float(cost.sum(dtype='f8'))
    size = int(lens[targets].sum())
    text = dict(bytes=size, bits=total/targets.size, bits_byte=total/size,
                unigram=float(uni.mean()), accuracy=float((targets==preds).mean()))
    passed = text['bits'] < text['unigram'] and all(
        names[k]['both'] >= need and names[k]['median']>0
        for k,need in [('medium',80),('far',80),('transfer',128)])
    return dict(text=text,names=names,training=training,decision='success' if passed else 'negative',
                rows=digest(out/'rows.json'),raw=digest(out/'predictions.npz'))


def main(mode, out, f257, cache, f228, f242):
    import subword_pairs as pairs
    torch.manual_seed(SEED)
    out.mkdir(parents=True,exist_ok=True)
    setup = bind(f257,SPEC,['subword_pairs','subword_dense','story_corpus','test_subword_dense',
                            'test_subword_pairs','audit258'])
    assert '4090' in setup['device']
    cases = pairs.prepare(f257,cache,f228,f242)
    pilots = pairs.prepare(f257,cache,f228,f242,pilot=True)
    assert cases[1].shape == (512,2,2,LENGTH) and pilots[1].shape == (16,2,2,LENGTH)
    setup.update(cases=fingerprint(cases[1]),pilots=fingerprint(pilots[1]))
    torch.manual_seed(SEED)
    if mode=='preflight':
        return preflight(out,f257,setup,pilots,cases)
    saved = load(out/'setup.json')
    assert saved.pop('observations') and saved == setup
    if mode=='run':
        assert not (out/'terminal.pt').exists()
        model,record = train(out,f257)
        result = assess(out,f257,cases,model,record,False)
        write(out/'scores.json',result)
    else:
        assert mode=='verify'
        result = load(out/'scores.json')
        record = result['training']
        assert record['weights']==digest(out/'terminal.pt')
        model = Reader().cuda()
        reserved = model.table.weight[WORDS:].detach().clone()
        model.load_state_dict(torch.load(out/'terminal.pt',map_location='cpu',weights_only=True))
        assert torch.equal(reserved,model.table.weight[WORDS:])
        assert assess(out,f257,cases,model,record,True) == result
        write(out/'verified.json',result)
    print(result)


if __name__ == '__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))

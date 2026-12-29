"""F191. Train a new symbol reader on a frozen continuous message."""
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from crossed_graph import digest, write
import latent_codec as codec
import latent_message as sender
import search_routes as audit

SPEC = audit.HERE.parent/'tasks/00179-latent-recipient.json'
STEPS = 3000
T = sender.T


def novel(train, report):
    """An 8-byte word fits a uint64 exactly, including leading/trailing zeroes."""
    windows = np.lib.stride_tricks.sliding_window_view(train.ravel(), 8)
    words = windows.copy().view(np.uint64).ravel()
    return ~np.isin(report.ravel().view(np.uint64), words)


def streams(cache):
    def take(name, start, count):
        return np.fromfile(cache/(name+'.bin'), np.uint8, offset=start*T,
                           count=count*T).reshape(count, T)
    train = take('train', 0, 256)
    valid = take('validation', 1, 1)
    report = take('report', 336, 16)
    assert len(set(map(bytes, [*train, *valid, *report]))) == 273
    unseen = novel(train, report)
    raw = train.tobytes()
    for i in np.linspace(0, len(unseen)-1, 40, dtype=int):
        assert (report.reshape(-1,8)[i].tobytes() not in raw) == unseen[i]
    return [torch.as_tensor(x, device='cuda') for x in (train[128:], valid, report)], unseen


def init():
    torch.manual_seed(191)
    return nn.Sequential(codec.Decoder(), nn.LayerNorm(256), nn.Linear(256, 256))


def step(m, opt, x, y, i):
    phase = max(0, (i-100)/(STEPS-100))
    opt.param_groups[0]['lr'] = .0008 * min(1., i/100) * (.55 + .45*math.cos(math.pi*phase))
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', torch.bfloat16):
        z = m(x)
    loss = F.cross_entropy(z.float().reshape(-1,256), y.flatten())
    loss.backward()
    norm = nn.utils.clip_grad_norm_(m.parameters(), 1.)
    opt.step()
    return torch.stack((loss.detach(), norm.detach()))


def accuracy(pred, labels):
    assert pred.shape == labels.shape and pred.shape[1] == 8 and len(pred)
    matches = pred == labels
    return dict(byte=float(matches.mean()), exact=float(matches.all(1).mean()),
                slots=matches.mean(0).tolist(), groups=len(pred))


def preflight(prior, src, old, valid, unseen, models):
    hidden = sender.states(src, old[2])
    moves, effects, isolation = [], [], []
    initial = init().state_dict()
    for kind, (enc, stats) in models.items():
        rec = sender.evaluate(src, hidden, old[3], stats, prior, enc, kind, True)
        ref = audit.load(prior/'verified.json')['results'][kind]
        assert all(v == ref[k] for k,v in rec.items())
        mu, scale = stats
        x = enc.encode(((sender.states(src, valid)-mu)/scale).reshape(-1,8,256))
        y = valid.reshape(-1,8).long()
        m = init()
        assert all(torch.equal(v, initial[k]) for k,v in m.state_dict().items())
        m = m.cuda()
        with torch.no_grad():
            z = m(x)
            alt = m(x.roll(5,0))
            isolation.append(float((z-alt.roll(-5,0)).abs().max()))
            effects.append(float((z-alt).abs().max()))
            pred = z.argmax(-1)
            scores = accuracy(pred.cpu().numpy(), y.cpu().numpy())
            assert scores['byte'] == float((pred == y).double().mean())
            assert scores['exact'] == float((pred == y).all(1).double().mean())
        before = m[-1].weight.detach().clone()
        opt = sender.optimizer(m)
        result = step(m, opt, x[:128], y[:128], 80)
        assert result.isfinite().all() and result[1] > 0
        assert all(int(opt.state[p]['step']) == 1 and p.grad.isfinite().all() for p in m.parameters())
        moves.append(float((before-m[-1].weight.detach()).abs().max()))
    obs = [(0,3), (0,3), (int(unseen.sum()),1), (min(effects),3), (min(moves),3),
           (max(isolation),3), (0,3)]
    spec = audit.load(SPEC)
    print('admission',obs)
    return [dict(metric=g['metric'], group=g['group'], value=float(v), count=n)
            for g,(v,n) in zip(spec['input']+spec['control']+spec['measurement'], obs, strict=True)]


@torch.no_grad()
def validate(m, messages, labels):
    return float((m(messages).argmax(-1)==labels).float().mean())


def fit(kind, path, train, y, valid, target, order):
    m = init().cuda()
    opt = sender.optimizer(m)
    trace = {'0':validate(m, valid, target)}
    hist = torch.empty((STEPS,2), device='cuda')
    for i, ids in enumerate(order, start=1):
        hist[i-1] = step(m, opt, train[ids], y[ids], i)
        if i in (500,1500,3000):
            assert hist[:i].isfinite().all() and all(int(opt.state[p]['step'])==i for p in m.parameters())
            trace[str(i)] = validate(m, valid, target)
            print(kind, i, 'validation', trace[str(i)], flush=True)
    torch.save(dict(kind=kind, weights=m.state_dict(), trace=trace, history=hist), path)


@torch.no_grad()
def score(out, kind, m, msg, rev, labels, unseen, verify):
    def read(x):
        z = torch.cat([m(chunk) for chunk in x.split(1024)])
        assert z.isfinite().all()
        return z.argmax(-1).byte().cpu().numpy()
    gold = labels.cpu().numpy()
    rows = dict(gold=gold, unseen=unseen, normal=read(msg), shifted=read(msg.roll(1,0)),
                reversed=read(rev))
    assert np.array_equal(rows['shifted'], np.roll(rows['normal'], 1, axis=0))
    path = out/(kind+'.npz')
    if verify:
        with np.load(path) as saved:
            for name,v in rows.items():
                np.testing.assert_array_equal(saved[name], v)
    else:
        np.savez(path, **rows)
    stats = {}
    for split, mask in [('seen', ~unseen), ('unseen', unseen), ('all', np.ones_like(unseen))]:
        stats[split] = {name:accuracy(rows[name][mask], gold[mask])
                        for name in ('normal','shifted','reversed')}
        stats[split]['follow'] = accuracy(rows['reversed'][mask], gold[mask,::-1])
    print(kind, 'unseen', stats['unseen']['normal'])
    return dict(stats, scores=digest(path))


def decision(results):
    a,b,c = [results[k]['unseen'] for k in sender.KINDS]
    rate = c['normal']['byte']
    checks = [rate >= .75, rate-max(a['normal']['byte'],b['normal']['byte']) >= .2,
              c['normal']['exact'] >= .1, rate-c['shifted']['byte'] >= .30]
    status = 'success' if all(checks) else ('inconclusive' if checks[0] and not checks[2] else 'negative')
    return dict(checks=checks, decision=status)


def main(mode, out, cache, archive, prior):
    if not __debug__:
        raise RuntimeError('Keep assertions on')
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    assert audit.load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    info, old = sender.bind(cache, archive)
    src = audit.frozen(archive, sender.SEED)
    data, unseen = streams(cache)
    info.update(spec_sha256=digest(SPEC), recipient=digest(Path(__file__)), prior=digest(prior/'verified.json'))
    ref = audit.load(prior/'verified.json')
    assert ref['decision']=='success' and ref['setup']==digest(prior/'setup.json')
    models = {}
    for kind in sender.KINDS:
        path = prior/(kind+'.pt')
        assert digest(path) == ref['results'][kind]['weights']
        enc, ckpt = sender.load(path)
        assert ckpt['kind']==kind
        models[kind] = enc.requires_grad_(False), (ckpt['mu'],ckpt['scale'])
        assert all(torch.equal(a,b) for a,b in zip(models['Mean'][1],models[kind][1]))
    out.mkdir(exist_ok=True, parents=True)
    gate = out/'setup.json'
    if mode=='preflight':
        write(gate, dict(info, observations=preflight(prior, src, old, data[1], unseen, models)))
        return
    verify = mode=='verify'
    assert mode in ('run','verify') and all(audit.load(gate)[k]==v for k,v in info.items())
    mu, scale = models['Mean'][1]
    groups = [((sender.states(src,x)-mu)/scale).view(-1,8,256) for x in data]
    targets = [x.long().view(-1,8) for x in data]
    order = torch.randint(len(groups[0]), (STEPS,128), device='cuda',
                          generator=torch.Generator(device='cuda').manual_seed(1910))
    results = {}
    for kind, (enc,_) in models.items():
        def encode(g):
            return torch.cat([enc.encode(x) for x in g.split(1024)])
        path = out/(kind+'.pt')
        val = encode(groups[1])
        if not verify:
            fit(kind, path, encode(groups[0]), targets[0], val, targets[1], order)
        saved = torch.load(path, weights_only=True, map_location='cuda')
        assert saved['kind']==kind and saved['history'].shape==(STEPS,2) and saved['history'].isfinite().all()
        m = init().cuda().eval()
        m.load_state_dict(saved['weights'])
        assert validate(m, val, targets[1]) == saved['trace'][str(STEPS)]
        results[kind] = dict(weights=digest(path), trace=saved['trace'], params=sum(p.numel() for p in m.parameters()),
               **score(out, kind, m, encode(groups[2]), encode(groups[2].flip(1)), data[2].view(-1,8), unseen, verify))
    obj = dict(setup=digest(gate), results=results, **decision(results))
    if verify:
        assert obj == audit.load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),obj)
    print(mode, obj['decision'], round(time.monotonic()-start,2), 'seconds')


if __name__=='__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))

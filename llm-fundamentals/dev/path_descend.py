"""F253. After a broad first round, bound the candidate queue independently of length."""
from collections import defaultdict
import math
from pathlib import Path
import sys

import numpy as np
import torch

import audit236
import audit253
from crossed_graph import digest, write
import path_order as order

path, coarse, shift, frozen = order.path, order.coarse, order.shift, order.frozen
SPEC = frozen.HERE.parent/'tasks/00241-path-descend.json'
F250 = '6f75b11a38cd8ae35dc22aa737a83d7531067894e3fc1abec5e0325c64407368'
FACTORS = (8, 16)
ARMS = ('Broad','Family','Wave')


def bind(cache, archive, cases, previous, source):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    assert digest(source/'scores.json')==digest(source/'verified.json')==F250
    data = frozen.load(source/'verified.json')
    assert data['decision']=='success' and data['setup']==digest(source/'setup.json')
    info, report, pilot, _ = order.bind(cache, archive, cases, previous)
    old = frozen.load(source/'setup.json')
    assert all(old[k]==v for k,v in info.items())
    assert shift.admitted(frozen.load(order.SPEC), old['observations'])
    info.update(spec_sha256=digest(SPEC), f250=F250)
    info['code'].update(frozen.sources('path_descend','audit253','test_path_descend'))
    return info, report, pilot, data['results']


def expand(bank, arm):
    """Keep every vote in the output. The queue only indexes possible future splits."""
    if arm=='Broad':
        y, a, l, _ = order.rerank(bank, arm)
        return y, a, l, len(order.BROAD)*l.numel()
    if arm not in ('Family','Wave'):
        raise ValueError(arm)
    a, l, z = [torch.nn.functional.pad(t, (0, 128), value=-1)
               for t in (bank.a, bank.l, bank.z)]
    # Chronological remote groups, then exact recent keys. For a shorter
    # row the same contiguous prefix can include masked singletons.
    n = max(0, int(np.max(bank.positions))//128-4)
    roots = n.bit_length()*(128//bank.factor)
    if roots<32:
        raise ValueError('F253 requires at least 32 starting groups')
    slots = torch.arange(roots, device=z.device).expand(len(l), -1)
    offset = bank.l.shape[1]
    work = 0
    for step, width in enumerate(order.BROAD):
        scores = z.gather(1, slots).masked_fill(l.gather(1, slots)<=0, -torch.inf)
        work += scores.numel()
        pick = slots.gather(1, scores.topk(width, dim=1).indices)
        left = a.gather(1, pick)
        old = l.gather(1, pick)
        valid = old>0
        child = torch.where(valid, old-1, -1)
        right = left+(1<<child.clamp_min(0))
        pair = bank.dots(torch.cat([left, right], 1), torch.cat([child, child], 1))
        # Wave can run out of pooled candidates. Preserve each unexpanded
        # leaf and append an invalid slot in lieu of a sibling.
        z.scatter_(1, pick, torch.where(valid, pair[:, :width], z.gather(1, pick)))
        l.scatter_(1, pick, torch.where(valid, child, old))
        fresh = slice(offset, offset+width)
        a[:, fresh] = right.masked_fill(~valid, 0)
        l[:, fresh] = child
        z[:, fresh] = pair[:, width:]
        new = torch.arange(offset, offset+width, device=z.device).expand(len(l), -1)
        if step==0 or arm=='Wave':
            slots = torch.cat([pick, new], 1)
        else:
            slots = torch.cat([slots, new], 1)
        offset += width
    score = (z+l.float()*math.log(2.)).masked_fill(l<0, -torch.inf)
    y = torch.bmm(score.softmax(-1)[:, None], bank.vectors(a, l, 1)).reshape(-1, 256)
    return y, a, l, work


def evaluate(m, cases, arms=ARMS, checks=None, verify=False):
    rows, ids = cases
    scores = defaultdict(list)
    stat = defaultdict(lambda: defaultdict(int))
    for i in range(0, len(rows), 2):
        few = rows[i:i+2]
        tokens = ids[i:i+2].flatten(0, 2).long().cuda()
        batch, pos, _, _ = order.search.requests(few)
        labels = tokens[batch, np.asarray(pos)+1]
        x, z = path.layers(m, tokens)
        bank = coarse.Bank(z, batch, pos)
        for f in FACTORS:
            bank.start(f)
            base = (bank.l>=0).sum(1)
            for arm in arms:
                y, a, l, work = expand(bank, arm)
                logits = path.logits(m, x[batch, pos], y)
                scores[f, arm].append(order.search.reduce_scores(logits, labels, batch, 2, verify))
                splits = (l>=0).sum(1)-base
                err = (splits>128)|(splits<0) if arm=='Wave' else splits!=128
                assert not err.any()
                counts = stat[f, arm]
                counts['heads'] += len(l)
                counts['full'] += int((splits==128).sum())
                counts['split'] += int(splits.sum())
                counts['dots'] += int((base+2*splits).sum())
                counts['padded'] += bank.l.numel()+256*len(l)
                counts['votes'] += l.numel()
                counts['rank'] += work
                if checks is not None:
                    checks['cost'].extend(err.tolist())
                    for j in (0, batch.index(4)):
                        sl = slice(4*j, 4*j+4)
                        ref = audit236.direct(z[batch[j]].cpu().numpy(), pos[j],
                                              a[sl].cpu().numpy(), l[sl].cpu().numpy())
                        checks['direct'].append(float(abs(y[j].cpu().numpy()-ref).max()))
    raw = {k: np.concatenate(v) for k, v in scores.items()}
    assert all(np.isfinite(x).all() for x in raw.values())
    return raw, stat


def preflight(archive, report, pilot, prior):
    facts = defaultdict(list)
    for s, old in prior.items():
        m = coarse.tree.install(frozen.frozen(archive, int(s)), 'Recent')
        raw, _ = evaluate(m, report, ('Broad',))
        for (f, a), values in raw.items():
            prior_scores = np.asarray(old['reads'][str(f)][a]['scores'])
            facts['restore'].extend(abs(values-prior_scores).ravel())
            facts['decisions'].extend(audit253.wins(values)!=audit253.wins(prior_scores))
        evaluate(m, pilot, checks=facts)
        q = pilot[0][0]['target']-1
        ids = pilot[1][0:1, 0, 0].long().cuda()

        def read():
            x, z = path.layers(m, ids)
            bank = coarse.Bank(z, [0], [q])
            logits = []
            for f in FACTORS:
                bank.start(f)
                for arm in ('Family','Wave'):
                    logits.append(path.logits(m, x[:, q], expand(bank, arm)[0]))
            return torch.cat(logits)

        before = read()
        ids[:, q+1:] ^= 77
        changed = read()
        ids[:, q] ^= 23
        facts['suffix'].extend((changed-before).abs().amax(1).tolist())
        facts['visible'].extend((changed-read()).abs().amax(1).tolist())
        print(s, 'checked', max(facts['restore']), max(facts['direct']), flush=True)
    return shift.observations(frozen.load(SPEC), facts)


def analyze(rows, s, raw, costs):
    draws = np.random.default_rng(253).integers(0, len(rows), (5000, len(rows)))
    results = {}
    for f in FACTORS:
        cell = results[str(f)] = {}
        for a in ARMS:
            x, c = raw[f, a], costs[f, a]
            ref, base = raw[f, 'Broad'], costs[f, 'Broad']
            vs = shift.paired(x, ref, draws)
            delta = -(x-ref).diagonal(axis1=1, axis2=2).mean(1)
            ci = np.percentile(delta[draws].mean(1), [2.5,97.5]).tolist()
            share = c['rank']/base['rank']
            floor = {'1461':163, '1462':165}[s]
            item = coarse.scatter.group(rows, x)
            checks = dict(wins=item['both']>=floor, flips=vs['won']+vs['lost']<=2,
                          loss=float(delta.mean())<=.01, rank=share<=.2,
                          budget=(c['dots']<=base['dots'] and c['padded']<=base['padded']
                                  and (a=='Wave' or c['split']==base['split'])))
            cell[a] = dict(**item, scores=x.tolist(), vs=vs, cost=dict(c),
                           delta=float(delta.mean()), ci=ci, share=share, checks=checks)
            print(s, f, a, item['both'], vs['won'], vs['lost'], share, checks, flush=True)
    passed = all(all(cell['Family']['checks'].values()) for cell in results.values())
    audit253.recount(s, results, passed)
    return dict(reads=results, passed=passed)


@torch.inference_mode()
def main(mode, out, cache, archive, *sources):
    if not __debug__:
        raise RuntimeError('Use assertions')
    meta, cases, pilot, prior = bind(cache, archive, *sources)
    out.mkdir(parents=True, exist_ok=True)
    setup = out/'setup.json'
    if mode=='preflight':
        obs = preflight(archive, cases, pilot, prior)
        write(setup, dict(**meta, observations=obs))
        print(obs)
        return
    assert mode in ('run', 'verify')
    saved = frozen.load(setup)
    assert all(saved[k]==v for k, v in meta.items())
    assert shift.admitted(frozen.load(SPEC), saved['observations'])
    old = frozen.load(out/'scores.json') if mode=='verify' else None
    results = {}
    for s in prior:
        m = coarse.tree.install(frozen.frozen(archive, int(s)), 'Recent')
        raw, costs = evaluate(m, cases, verify=bool(old))
        if old:
            for (f, a), x in raw.items():
                ref = np.array(old['results'][s]['reads'][str(f)][a]['scores'])
                np.testing.assert_allclose(x, ref, rtol=0, atol=1e-6)
                raw[f, a] = ref
        results[s] = analyze(cases[0], s, raw, costs)
    passed = all(r['passed'] for r in results.values())
    data = dict(setup=digest(setup), results=results, decision='success' if passed else 'negative')
    if old:
        assert data==old
    write(out/('verified.json' if old else 'scores.json'), data)
    print(mode, data['decision'])


if __name__=='__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))

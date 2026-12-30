"""F250. Re-rank a disjoint tree cover eight times under a fixed split budget."""
from collections import defaultdict
import math
from pathlib import Path
import sys

import numpy as np
import torch

import audit236
import audit246
import audit250
from crossed_graph import digest, write
import path_coarse as coarse

path, shift, search, frozen = coarse.path, coarse.shift, coarse.search, coarse.frozen
SPEC = frozen.HERE.parent/'tasks/00238-path-order.json'
F246 = '4a1323e1a53098612ca768cc354c81fd5ee65d071ca35a295022dfddaed5d3d1'
FACTORS = (4, 8, 16)
BROAD = (32, 32, 16, 16, 8, 8, 8, 8)
ROUNDS = dict(Broad=BROAD, Late=BROAD[::-1], Even=(16,)*8, Reverse=BROAD)


def bind(cache, archive, cases, previous):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    for root, sha in [(cases, coarse.F242), (previous, F246)]:
        assert digest(root/'scores.json')==digest(root/'verified.json')==sha
        assert frozen.load(root/'verified.json')['setup']==digest(root/'setup.json')
        meta = frozen.load(root/'setup.json')
        assert meta['code']==frozen.sources(*meta['code'])
        assert str(torch.__version__)==meta['torch']
    assert shift.admitted(frozen.load(coarse.SPEC), meta['observations'])
    assert meta['source']==coarse.F242
    source = frozen.load(cases/'setup.json')
    assert shift.admitted(frozen.load(coarse.previous.SPEC), source['observations'])
    assert digest(archive/'verified.json')==source['f157']
    assert '3090' in torch.cuda.get_device_name()
    assert torch.get_float32_matmul_precision()=='highest'
    frozen.inputs(cache, archive, 'report')
    report, pilot = [coarse.previous.deep._read(cases, source, part) for part in (False, True)]
    code = {**meta['code'], **frozen.sources('path_order', 'audit250', 'test_path_order')}
    info = dict(spec_sha256=digest(SPEC), source=F246, cases=coarse.F242,
                code=code, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                weights=source['weights'], stream=source['stream'])
    return info, report, pilot, frozen.load(previous/'verified.json')['results']


def rerank(bank, arm):
    """Replace the selected slot by its left child. Append the right child."""
    size = bank.l.shape[1]
    widths = ROUNDS[arm]
    pad = sum(widths)
    a, l, z = [torch.nn.functional.pad(t, (0, pad), value=-1)
               for t in (bank.a, bank.l, bank.z)]
    initial = l>0
    cursor = size
    for count in widths:
        rank = -z if arm=='Reverse' else z
        choose = rank.masked_fill(l<=0, -torch.inf).topk(count, dim=1).indices
        initial.scatter_(1, choose, False)
        left = a.gather(1, choose)
        level = l.gather(1, choose)-1
        right = left+(1<<level.clamp_min(0))
        pair = bank.dots(torch.cat([left, right], 1), torch.cat([level, level], 1))
        for values, v, w in [(l, level, level), (a, left, right),
                              (z, pair[:, :count], pair[:, count:])]:
            values.scatter_(1, choose, v)
            values[:, cursor:cursor+count] = w
        cursor += count
    assert cursor==size+128
    # Exactly 128 extra votes is possible only if every expansion was legal.
    assert torch.equal((l>=0).sum(1), (bank.l>=0).sum(1)+128)
    score = (z+l.float()*math.log(2.)).masked_fill(l<0, -torch.inf)
    y = torch.bmm(score.softmax(-1)[:, None], bank.vectors(a, l, 1)).reshape(-1, 256)
    sources = (bank.l>0).sum(1)-initial.sum(1)
    return y, a, l, sources


def evaluate(m, cases, verify=False, checks=None, controls=False):
    rows, ids = cases
    scores = defaultdict(list)
    costs = defaultdict(lambda: defaultdict(int))
    for i in range(0, len(rows), 2):
        few = rows[i:i+2]
        input_ids = ids[i:i+2].flatten(0, 2).long().cuda()
        batch, pos, hints, owner = search.requests(few)
        label = input_ids[batch, np.asarray(pos)+1]
        x, z = path.layers(m, input_ids)
        bank = coarse.Bank(z, batch, pos)
        for f in FACTORS:
            bank.start(f)
            if controls:
                for arm in ('Base', 'Key4'):
                    y = (bank.read('Base') if arm=='Base' else bank.open(bank.choices(4)[0]))[0]
                    logits = path.logits(m, x[batch, pos], y)
                    scores[f, arm].append(search.reduce_scores(logits, label, batch, 2, verify))
                continue
            for arm in ROUNDS:
                y, a, l, initial = rerank(bank, arm)
                logits = path.logits(m, x[batch, pos], y)
                scores[f, arm].append(search.reduce_scores(logits, label, batch, 2, verify))
                stat, cuts, whole = search.metrics(bank, a, l, hints, 'Base')
                stat['padded'] += 256*stat['heads']
                stat['rank_inputs'] = 8*l.numel()
                stat['initial'] = int(initial.sum())
                stat['complete'] = sum(int(whole[np.asarray(owner)==j].any()) for j in range(2))
                for key, v in stat.items():
                    costs[f, arm][key] += v
                if checks is not None:
                    checks['cost'].extend((cuts!=128).tolist())
                    for j in (0, batch.index(4)):
                        sl = slice(j*4, j*4+4)
                        ref = audit236.direct(z[batch[j]].cpu().numpy(), pos[j],
                                              a[sl].cpu().numpy(), l[sl].cpu().numpy())
                        checks['direct'].append(float(abs(y[j].cpu().numpy()-ref).max()))
    raw = {key: np.concatenate(parts) for key, parts in scores.items()}
    assert all(np.isfinite(x).all() for x in raw.values())
    return raw, costs


def edit(m, pilot):
    q = pilot[0][0]['target']-1
    ids = pilot[1][0:1, 0, 0].long().cuda()

    def read():
        x, z = path.layers(m, ids)
        bank = coarse.Bank(z, [0], [q])
        logits = []
        for f in FACTORS:
            bank.start(f)
            for arm in ROUNDS:
                y = rerank(bank, arm)[0]
                logits.append(path.logits(m, x[:, q], y))
        return torch.cat(logits)
    before = read()
    ids[:, q+1:] ^= 223
    after = read()
    ids[:, q] ^= 15
    return (before-after).abs().amax(1).tolist(), (read()-after).abs().amax(1).tolist()


def preflight(archive, report, pilot, prior):
    facts = defaultdict(list)
    for row in report[0]+pilot[0]:
        for f in FACTORS:
            audit246.layout(row, f, coarse.ranges)
            facts['layout'].append(0)
    for s, seed in prior.items():
        m = coarse.tree.install(frozen.frozen(archive, int(s)), 'Recent')
        raw, _ = evaluate(m, report, controls=True)
        for (f, a), x in raw.items():
            ref = np.asarray(seed[str(f)][a]['scores'])
            facts['restore'].extend(abs(x-ref).ravel())
            facts['decisions'].extend(audit250.wins(x)!=audit250.wins(ref))
        evaluate(m, pilot, checks=facts)
        later, visible = edit(m, pilot)
        facts['suffix'].extend(later)
        facts['visible'].extend(visible)
        print(s, 'reproduced', max(facts['restore']), max(facts['direct']), flush=True)
    return shift.observations(frozen.load(SPEC), facts)


def summarize(rows, s, raw, costs):
    draws = np.random.default_rng(250).integers(0, len(rows), (5000, len(rows)))
    groups = {}
    for f in FACTORS:
        cell = groups[str(f)] = {}
        for arm in ROUNDS:
            scores = raw[f, arm]
            vs = {b: shift.paired(scores, raw[f, b], draws) for b in ROUNDS}
            cell[arm] = dict(coarse.scatter.group(rows, scores), scores=scores.tolist(),
                             vs=vs, cost=dict(costs[f, arm]))
        print(s, f, {a: r['both'] for a, r in cell.items()}, flush=True)
    b = groups['8']['Broad']
    passed = (b['both']>={'1461':163,'1462':165}[s] and b['median']>0
              and all(b['vs'][a]['gain']>=.05 and b['vs'][a]['ci'][0]>0
                      for a in ('Late','Reverse')))
    audit250.recount(s, groups, passed)
    return dict(reads=groups, passed=bool(passed))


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
        results[s] = summarize(cases[0], s, raw, costs)
    passed = all(r['passed'] for r in results.values())
    data = dict(setup=digest(setup), results=results, decision='success' if passed else 'negative')
    if old:
        assert data==old
    write(out/('verified.json' if old else 'scores.json'), data)
    print(mode, data['decision'])


if __name__=='__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))

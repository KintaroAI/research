"""C57. Correct for marginal exposure without changing C55 choices or prototypes."""
import argparse
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path

import torch
from cell_curiosity import BATCH, STEPS, WIDTH, dataset, joint, metrics
from prototype_swaps import archived, assignments, read
from frequency_page import page


WRONG = [''.join(map(str, p)) for p in permutations(range(4)) if all(i != j for i,j in enumerate(p))]
NAMES = ['Original', 'Adjusted']


def corrected(counts, key):
    """Operate separately on each cell (units x classes). Leave the prior alone."""
    if key == 'Original':
        return counts
    f = counts - 1
    assert f.min() >= 0
    divisor = f.sum(0) + 1
    if key != 'Adjusted':
        divisor = divisor[[int(x) for x in key]]
    scaled = f / divisor
    mixed = (f > 0).sum(1) > 1
    result = counts.clone()
    result[mixed] = 1 + scaled[mixed] * (f[mixed].sum(1, keepdim=True) /
                                           scaled[mixed].sum(1, keepdim=True))
    assert (result >= 1).all() and (counts.sum(1)-result.sum(1)).abs().max() < 1e-12
    return result


def forecasts(x, a, b):
    first = read(assignments(x, a), a)
    ids = assignments(x, b)
    data = [torch.tensor(cell['counts'], dtype=torch.float64) for cell in b]
    result = {}
    for name in NAMES+WRONG:
        predictions = []
        for samples, winners in zip(data, ids, strict=True):
            rows = corrected(samples, name)
            predictions.append((rows / samples.sum(1, keepdim=True))[winners])
        result[name] = torch.stack(predictions).mean(0)
    return first, result


def score(p, y, early, late):
    brier, _ = metrics(p, y)
    correct = p.argmax(1) == y
    return dict(total=len(y), correct=int(correct.sum()), brier=brier,
                restored=int((early & ~late & correct).sum()), damaged=int((late & ~correct).sum()),
                retained=int((~early & late & correct).sum()), lost=int((early & ~correct).sum()),
                gained=int((~early & correct).sum()), ties=int(((p == p.amax(1, keepdim=True)).sum(1)>1).sum()))


def calculate(x, y, states, scores, pattern):
    groups, answer = [], {}
    for side, field in enumerate(('left','right')):
        inputs = x[:, side*WIDTH:(side+1)*WIDTH]
        a, ps = forecasts(inputs, states['16'][side], states['64'][side])
        groups.append((a, ps))
        b, t = ps['Original'], y[:,side]
        hits, end = a.argmax(1) == t, b.argmax(1) == t
        for k, p in [('16',a), ('64',b)]:
            assert metrics(p, t) == (scores[k]['local_brier'][side],scores[k]['local_accuracy'][side])
        answer[field] = []
        for i in range(4):
            keep = t == i
            for k, good in [('16',hits), ('64',end)]:
                row = pattern[k][side][i]
                assert (row['total'],row['correct']) == (int(keep.sum()),int(good[keep].sum()))
            answer[field].append({name:score(p[keep], t[keep], hits[keep], end[keep])
                                  for name,p in ps.items()})
    (a0,p0), (a1,p1) = groups
    a = joint(a0,a1)
    b = joint(p0['Original'],p1['Original'])
    t = 4*y[:,0]+y[:,1]
    for k,p in [('16',a), ('64',b)]:
        assert metrics(p,t) == (scores[k]['brier'],scores[k]['accuracy'])
    early, late = a.argmax(1) == t, b.argmax(1) == t
    answer['joint'] = {k:score(joint(p0[k],p1[k]),t,early,late) for k in NAMES}
    for l,r in product(WRONG,repeat=2):
        answer['joint'][l+'-'+r] = score(joint(p0[l],p1[r]),t,early,late)
    return answer


def wrong(rows, key):
    values = [r[key] for name,r in rows.items() if name not in NAMES]
    assert len(values) in (9,81)
    return sum(values)/len(values)


def qualify(rows):
    b,c = rows['Original'], rows['Adjusted']
    return (c['brier'] < min(b['brier'],wrong(rows,'brier')) and c['correct'] >= b['correct']
            and c['retained']*2 > b['gained'])


def verdict(summary):
    primary = summary[0]['runs']['Warmup']['left'][1]
    restored = primary['Adjusted']['restored']
    assert primary['Original']['lost'] == 607
    print('Focal',restored,wrong(primary,'restored'),primary['Adjusted'])
    repair = 2*restored > 607 and restored > wrong(primary,'restored')
    print('Targeted repair',repair)
    for policy in summary[0]['runs']:
        tests = [s['runs'][policy]['joint'] for s in summary]
        gain = all(qualify(t) for t in tests)
        harm = all(t['Adjusted']['brier'] > t['Original']['brier'] for t in tests)
        print(policy,'network', 'pass' if gain else 'harm' if harm else 'inconclusive')
        for s, t in zip(summary,tests,strict=True):
            local = s['runs'][policy]['left'] + s['runs'][policy]['right']
            print(s['seed'],[round(t[k]['brier'],6) for k in NAMES],round(wrong(t,'brier'),6),
                  [t[k]['correct'] for k in NAMES], t['Adjusted']['retained'],t['Original']['gained'],
                  [round(min(r[k]['correct']/r[k]['total'] for r in local),5) for k in NAMES])
        if policy=='Warmup':
            print('Advance to live Warmup',gain and repair)


@torch.no_grad()
def run(control, out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    archive = [archived(control, k) for k in ('evidence','summary','coverage')]
    summary = []
    for seed, evidence, scores, patterns in zip((42,43), *archive, strict=True):
        assert seed == evidence['seed'] == scores['seed'] == patterns['seed']
        x,y = dataset(seed)
        results = {}
        for policy,trace in evidence['runs'].items():
            results[policy] = calculate(x[STEPS*BATCH:],y[STEPS*BATCH:],trace['states'],
                                        scores['runs'][policy],patterns['runs'][policy])
        summary.append(dict(seed=seed,runs=results))
    verdict(summary)
    out.mkdir(parents=True, exist_ok=False)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    (out/'comparison.html').write_text(page(summary))
    with (out/'SHA256SUMS').open('w') as f:
        for name in ('summary.json','comparison.html'):
            print(sha256((out/name).read_bytes()).hexdigest(), ' '+name, file=f)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--control',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    run(**vars(parser.parse_args()))

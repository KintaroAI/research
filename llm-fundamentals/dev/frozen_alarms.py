"""F118. CPU-only frozen prefix cache and blind alarm comparisons."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from flexible_routing import table_cost
from learning_score import allowed
from learning_text import check, FIXED
import shift_text
import tiny_experts as te

N, HISTORY, DURATION = 32768, 288, 16384
OFFSETS = tuple(2048*k+start for k in range(8) for start in (276, 308))
RULES = ('Winner', 'Loss', 'Either')
CONTROLS = {'SG': {0: None, 276: 302, 308: 335}, 'GS': {0: None, 276: 303, 308: 332}}
ARCHIVE = {0: 'Plain', 276: 'Early', 308: 'Late'}
SCALE = 32*np.log(2)
DEV = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def choose(prefix, mask):
    """One nats sum per prefix and original. Lower index wins ties."""
    assert prefix.shape == mask.shape and mask.any(axis=1).all()
    cost = np.where(mask, prefix, np.inf)
    return cost.argmin(axis=1), cost.min(axis=1)/SCALE


def windows(x):
    """Latest 32 and prior 256, first result after 288 history plus one."""
    sums = x.cumsum(axis=0)
    return sums[288:] - sums[256:-32], sums[256:-32] - sums[:-288]


def signals(ids, bpc):
    """Evaluate continuously. No onset time or style is passed here."""
    recent, before = windows((ids[:, None] == np.arange(4)).astype(np.int32))
    eligible = np.where(before < 64, recent, 0).max(axis=1)
    latest, baseline = windows(bpc)
    _, squares = windows(bpc**2)
    sd = np.sqrt(np.maximum(0., (squares - baseline**2/256)/255))
    threshold = baseline/256 + 5*sd*np.sqrt(1/32+1/256)
    excess = latest/32 - threshold
    winner, loss = eligible >= 24, excess > 0
    return np.stack((winner, loss, winner | loss)), eligible, excess


def describe(hits, offset):
    """Credit only the first hit. Later crossings and new runs are diagnostic."""
    assert len(hits) == N and hits.dtype == bool
    starts = hits & ~np.r_[False, hits[:-1]]
    t = int(starts.argmax()) + 1 if starts.any() else None
    if not offset:
        cuts = [N]*3
        status = 'quiet' if t is None else 'false'
    else:
        cuts = [offset, offset+64, offset+DURATION]
        if t is None:
            status = 'miss'
        elif t <= offset:
            status = 'early'
        elif t <= offset+64:
            status = 'timely'
        else:
            status = 'late' if t <= offset+DURATION else 'return'

    def tally(a):
        return [int(part.sum()) for part in np.split(a, cuts)]

    return dict(alarm=t, status=status, passed=status in ('quiet', 'timely'),
                windows=tally(hits), runs=tally(starts))


def overlay(original, changed, offset):
    x = original.copy()
    if offset:
        band = slice(HISTORY+offset, HISTORY+offset+DURATION)
        x[band] = changed[band]
    return x


def review(ids, bpc, eligible, excess, offset):
    """First 64 diagnostic, evaluated only after all alarms are fixed."""
    k = HISTORY + offset
    prior, first = slice(k-256, k), slice(k, k+64)
    section = slice(offset, offset+64)
    return dict(prior=np.bincount(ids[prior], minlength=4).tolist(),
                changed=np.bincount(ids[first], minlength=4).tolist(),
                prior_bpc=float(bpc[prior].mean()), changed_bpc=float(bpc[first].mean()),
                eligible=eligible[section].tolist(), excess=excess[section].tolist())


def control(up, order, offset, rows, prefix, mask, ids, t):
    """Check the exact F113 stream, invitations, archived losses and Winner alarm."""
    case = ARCHIVE[offset]
    path = up/order/case
    state = read(path/'state.json')
    assert (state['case'], state['order'], state['seed']) == (case, order, 2701)
    assert state['data']['stream'] == te.digest(rows.tobytes())
    with np.load(path/'train.npz') as z:
        np.testing.assert_array_equal(z['mask'], mask, strict=True)
        reference = z['originals'][:, :32].sum(axis=1, dtype=np.float64)
    error = float(np.abs(reference-prefix).max()/SCALE)
    assert error < .0001, (order, case, error)
    old, loss = choose(reference, mask)
    hits = signals(old, loss)[0][0]
    assert describe(hits, offset)['alarm'] == t == state['alarm'] == CONTROLS[order][offset]
    return dict(error=error, alarm=t, different=int((old != ids).sum()),
                reference=te.digest(reference.tobytes()))


@torch.inference_mode()
def cache(fixed, base, out, order, data):
    """Once per rendering, irrespective of invitations. All scores are prequential."""
    check(fixed, FIXED, [order+'.npz'])
    with np.load(fixed/(order+'.npz')) as table:
        costs = table['bi'], table['tri']
        cutoff = table['cutoffs'][0, 0]
    start = base/order/'00000'
    info = read(start/'state.json')
    meta = info['provenance']
    assert info['end'] == 0 and meta['data'] == read(base/'data.json')['hashes']
    assert (meta['order'], meta['seed'], meta['cutoff']) == (order, 2701, cutoff)
    for name in ('matched_text.py', 'flexible_routing.py', 'tiny_experts.py'):
        assert te.digest((DEV/name).read_bytes()) == meta['code'][name]
    children = torch.load(start/'Table.pt', map_location='cpu', weights_only=True)
    stamps = info['arms']['Table']['fingerprints']['models']
    assert len(stamps) == len(children) == 4
    nets = []
    for child in children:
        net = te.Model(200, 0).eval()
        net.load_state_dict(child['model'])
        nets.append(net)
    assert [te.model_hash(net) for net in nets] == stamps
    archive = {}
    for key, rows in data.items():
        scores = table_cost(costs, rows[:, :33])
        archive[key+'_mask'] = allowed(scores, cutoff, 'Table')
        ids = torch.tensor(rows[:, :33], dtype=torch.long)
        losses = []
        for net in nets:
            sums = []
            for x in ids.split(128):
                logits = net(x[:, :-1])[0]
                nats = te.losses(logits, x[:, 1:]).view(-1, 32)
                sums.append(nats.sum(1, dtype=torch.float64).numpy())
            losses.append(np.concatenate(sums))
        total = np.column_stack(losses)
        assert np.isfinite(total).all() and total.min() > 0
        archive[key+'_prefix'] = total
        print(order, key, 'cached 32-target losses', total.shape, te.digest(total.tobytes()))
    assert [te.model_hash(net) for net in nets] == stamps
    np.savez(out/(order+'.npz'), **archive)
    return stamps, archive


def analyze(up, data, order, archive):
    cases, packed, checks = {}, {}, {}
    for style, rows in data.items():
        for offset in OFFSETS if style != 'Plain' else (0,):
            prefix = overlay(archive['Plain_prefix'], archive[style+'_prefix'], offset)
            table = overlay(archive['Plain_mask'], archive[style+'_mask'], offset)
            changed = slice(HISTORY+offset, HISTORY+offset+DURATION)
            edits = data['Plain'][changed] != rows[changed]
            changed_chars = [int(edits[:, s].sum()) for s in (0, slice(1, 33), slice(1, None))]
            for access, mask in (('Table', table), ('Free', np.ones_like(table))):
                key = f'{order}-{style}-{offset}-{access}'
                ids, bpc = choose(prefix, mask)
                flags, eligible, excess = signals(ids, bpc)
                packed[key] = np.packbits(flags, axis=1)
                rules = {name: describe(hits, offset) for name, hits in zip(RULES, flags, strict=True)}
                calls = int(mask[HISTORY:].sum())
                cases[key] = dict(rules=rules, edits=changed_chars, history=int(mask[:HISTORY].sum()),
                                  prefixes=calls, targets=32*calls,
                                  excluded=int((ids[HISTORY:] != prefix[HISTORY:].argmin(1)).sum()),
                                  focus=review(ids, bpc, eligible, excess, offset) if offset else None)
                if access == 'Table' and style in ('Plain', 'io') and offset in ARCHIVE:
                    stream = overlay(data['Plain'], rows, offset)
                    checks[ARCHIVE[offset]] = control(up, order, offset, stream, prefix, mask,
                                                       ids, rules['Winner']['alarm'])
    return cases, packed, checks


def run(fixed, base, up, out):
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    source = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=DEV, text=True).strip()
    print('F118', source, 'torch', torch.__version__, 'CPU', torch.get_num_threads(), 'threads')
    rendered = shift_text.render(base)
    with np.load(base/'data.npz') as z:
        shift_text.check_overlap(rendered, z['test'][:2560])
    print('Checked all alignments, sources and 48-byte exclusions')
    data = {k: x[N-HISTORY:2*N] for k, x in rendered.items()}
    summary = dict(source=source, torch=str(torch.__version__), threads=torch.get_num_threads(),
                   rendered={k: te.digest(x.tobytes()) for k, x in rendered.items()},
                   frozen={}, controls={}, cases={})
    out.mkdir(parents=True)
    crossings = {}
    for order in ('SG', 'GS'):
        summary['frozen'][order], archive = cache(fixed, base, out, order, data)
        cases, packed, summary['controls'][order] = analyze(up, data, order, archive)
        print(order, 'F113 controls', summary['controls'][order])
        summary['cases'].update(cases)
        crossings.update(packed)
    np.savez_compressed(out/'crossings.npz', **crossings)
    summary['passed'] = {mode: {r: all(case['rules'][r]['passed'] for k, case in
                                       summary['cases'].items() if k.endswith('-'+mode))
                                for r in RULES} for mode in ('Table', 'Free')}
    (out/'summary.json').write_text(json.dumps(summary, allow_nan=False, indent=2)+'\n')
    print('Pass across all conditions', summary['passed'])


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))

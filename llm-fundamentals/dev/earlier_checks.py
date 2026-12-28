"""F106. Advance paid backup checks using the moving pair's completed losses."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import access_backup as f100
import backup_patience as f105

ARMS = ('clock', 'fixed', 'lag', 'recent')
SOURCES = ('online', 'G', 'S', 'H')
PHASES = f100.PHASES
CUTS = f100.CUTS
LIMIT = f100.LIMIT
FIELDS = ('paid', 'vote', 'moved', 'won', 'ready', 'loss')


@dataclass(frozen=True)
class State:
    prob: tuple
    blocks: int = 0
    due: tuple = ()     # remaining block indices in the current four-block frame
    credit: int = 0    # how many more paid checks may vote without a win
    history: tuple = ()  # completed pair losses, one mean per eight targets


def alarm(arm, history):
    if arm in ('clock', 'fixed'):
        return False
    stop = len(history) - (16 if arm == 'lag' else 0)
    if stop < 17:
        return False
    return history[stop-1] - sum(history[stop-17:stop-1])/16 > LIMIT


def play(state, arm, phase, raw, never, parent):
    """Choose each paid slot before processing any scores in that slot."""
    assert arm in ARMS and phase in PHASES
    assert raw.shape == (len(never), 3) and len(never) % 8 == 0
    due, credit, history = state.due, state.credit, state.history
    n = len(raw)//8
    paid, vote, moved, won, ready = np.zeros((5, n), dtype=bool)
    for j in range(n):
        block = state.blocks + j
        pos = block % 4
        if pos == 0:
            assert not due
            # Match F100 Clock. Offset 24 has no carry-in before the save.
            due = tuple(i for i in range(4)
                        if (block + i >= phase//8 and (i-phase//8) % 4 < 2))
        ready[j] = arm == 'clock' or credit > 0
        if due and (due[0] == pos or alarm(arm, history)):
            assert pos <= due[0]
            paid[j] = True
            moved[j] = pos < due[0]
            vote[j] = ready[j]
            due = due[1:]
        # The prediction is now committed. Observe this block.
        start = j*8
        pair_loss = float(never[start:start+8].mean())
        history = history[-32:] + (pair_loss,)
        if paid[j] and arm != 'clock':
            backup = float(raw[start:start+8, 2].mean())
            assert np.isfinite(backup)
            won[j] = pair_loss - backup > LIMIT
            credit = 2 if won[j] else max(credit-1, 0)
    # F100 combines probabilities target by target. Its only backup inputs
    # are committed votes, masked here as well as inside the filter.
    routed = np.zeros_like(raw)
    routed[:, :2] = raw[:, :2]
    mask = vote.repeat(8)
    routed[mask, 2] = raw[mask, 2]
    loss, prob = f100.route(state.prob, routed, vote, parent)
    return State(prob, state.blocks+n, due, credit, history), dict(
        paid=paid, vote=vote, moved=moved, won=won, ready=ready, loss=loss)


def replay(data, arm):
    initial, stream, never, visits, parent = data
    phases = []
    for phase in PHASES:
        end, stream_trace = play(State(initial.prob), arm, phase, stream, never, parent)
        trace = {'online_'+k: v for k, v in stream_trace.items()}
        for skill, rows in visits.items():
            outcomes = [play(end, arm, phase, raw, pair, parent)[1] for raw, pair in rows]
            for field in FIELDS:
                trace[skill+'_'+field] = np.stack([one[field] for one in outcomes])
        phases.append(trace)
    return {name: np.stack([t[name] for t in phases]) for name in phases[0]}


def reference(ref, rule, source, field='cost'):
    return ref[rule+'_'+('' if source == 'online' else source+'_')+field]


def check_baselines(data, ref, swap):
    initial, stream, never, visits, parent = data
    f100.check(never, ref['never_cost'])
    for skill, rows in visits.items():
        f100.check(np.stack([base for _, base in rows]), reference(ref, 'never', skill))
    if swap:
        assert np.mean(ref['never_G_cost'] - ref['always_G_cost']) > LIMIT
    always, end = f100.route(initial.prob, stream, np.ones(len(stream)//8, bool), parent)
    f100.check(always, ref['always_cost'])
    for skill, rows in visits.items():
        losses = [f100.route(end, row, np.ones(16, bool), parent)[0] for row, _ in rows]
        f100.check(np.stack(losses), reference(ref, 'always', skill))
    clock = replay(data, 'clock')
    for i, phase in enumerate(PHASES):
        for source in SOURCES:
            tag = 'clock'+str(phase)
            f100.check(clock[source+'_loss'][i], reference(ref, tag, source))
            np.testing.assert_array_equal(clock[source+'_vote'][i],
                                          reference(ref, tag, source, 'active'))
    return clock


def summarize(trace, ref):
    scores = {}
    for source in SOURCES:
        n = 65536 if source == 'online' else 128
        paid, vote, moved, won, ready = (trace[source+'_'+k][..., -n//8:] for k in FIELDS[:-1])
        loss = trace[source+'_loss'][..., -n:]
        always = reference(ref, 'always', source)[..., -n:]
        assert loss.shape == (4, *always.shape)
        np.testing.assert_array_equal(vote, ready & paid)
        assert not ((vote | moved | won) & ~paid).any()
        # Enforce the bill on each visit and every 32 targets in stream H.
        assert (paid.reshape(-1, 4).sum(1) == 2).all()
        cuts = (n,) if source == 'online' else CUTS
        by_phase = (loss-always).reshape(4, -1).mean(1)
        scores[source] = dict(
            costs=[float(loss[..., :k].mean()) for k in cuts],
            gap=float(by_phase.mean()), phases=by_phase.tolist(),
            paid=int(paid.sum()*8), votes=int(vote.sum()*8),
            advanced=int(moved.sum()), advanced_wins=int((moved & won).sum()))
    paid, vote, ready = (trace['G_'+k] for k in ('paid', 'vote', 'ready'))
    seen = np.logical_or.accumulate(vote, axis=-1)
    delta = trace['G_loss'] - ref['always_G_cost']
    stages = (~seen, vote, seen & ready & ~paid, seen & ~ready)
    parts = [float((delta*m.repeat(8, axis=-1)).mean()) for m in stages]
    f100.check(sum(parts), scores['G']['gap'])
    return dict(scores=scores, passed=bool(max(s['gap'] for s in scores.values()) <= LIMIT),
                first_paid=(paid.argmax(-1)*8).tolist(),
                first_vote=np.where(seen[..., -1], vote.argmax(-1)*8, 128).tolist(),
                interrupted=int((seen & ~vote).any(-1).sum()), parts=parts)


def totals(cases, arm):
    group = [c[arm] for c in cases.values()]
    swaps = [c[arm] for c in cases.values() if c['change'] == 'io']
    assert len(group) == 12 and len(swaps) == 4
    first = np.array([c['first_vote'] for c in swaps])
    return dict(passed=sum(c['passed'] for c in group),
                online={k: sum(c['scores']['online'][k] for c in group)
                        for k in ('paid', 'votes', 'advanced', 'advanced_wins')},
                swap_G={k: sum(c['scores']['G'][k] for c in swaps)
                        for k in ('paid', 'votes', 'advanced', 'advanced_wins')},
                costs=np.mean([c['scores']['G']['costs'] for c in swaps], axis=0).tolist(),
                phases=np.mean([c['scores']['G']['phases'] for c in swaps], axis=0).tolist(),
                parts=np.mean([c['parts'] for c in swaps], axis=0).tolist(),
                wait=float(first.mean()), check_wait=float(np.mean([c['first_paid'] for c in swaps])),
                immediate=int((first == 0).sum()), misses=int((first == 128).sum()),
                interrupted=sum(c['interrupted'] for c in swaps))


def run(source, control, out):
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    f98 = f105.checked(source, f100.MANIFEST)
    archive = f105.checked(control, f105.CONTROL)
    initial = json.loads(f98('summary.json').read_text())
    previous = json.loads(archive('backup/summary.json').read_text())
    assert previous['source'] == f100.MANIFEST and previous['eligible']
    assert initial['seed'] == 2701 and initial['cases'].keys() == previous['cases'].keys()
    if (out/'summary.json').exists():
        raise FileExistsError(out)
    folder = out/'traces'
    folder.mkdir(parents=True, exist_ok=False)
    cases = {}
    for name, item in initial['cases'].items():
        case = cases[name] = dict(change=item['change'])
        with np.load(f98(name+'.npz')) as raw:
            data = f105.inputs(raw, item)
        with np.load(archive('backup/'+name+'.npz')) as z:
            ref = dict(z)
        clock = check_baselines(data, ref, item['change'] == 'io')
        records = {}
        for arm in ARMS:
            trace = clock if arm == 'clock' else replay(data, arm)
            case[arm] = summarize(trace, ref)
            for key, arr in trace.items():
                if arm in ('lag', 'recent'):
                    np.testing.assert_array_equal(arr[0], records['fixed_'+key][0])
                records[arm+'_'+key] = arr
        np.savez_compressed(folder/(name+'.npz'), **records)
        print(name, {a: round(case[a]['scores']['G']['gap'], 6) for a in ARMS})
    counts = {arm: totals(cases, arm) for arm in ARMS}
    recent = counts['recent']
    assert recent['swap_G']['advanced'] > 0
    earlier = all(recent['wait'] < counts[a]['wait'] for a in ('fixed', 'lag'))
    better = all(recent['costs'][-1] < counts[a]['costs'][-1] for a in ARMS[:-1])
    result = dict(cases=cases, totals=counts, earlier=earlier, better=better,
                  adopt=earlier and better and recent['passed'] == 12,
                  seed=initial['seed'], cuts=CUTS, phases=PHASES,
                  source=f100.MANIFEST, control=f105.CONTROL,
                  files={p.name: f100.digest(p) for p in
                         (Path(__file__), Path(f100.__file__), Path(f105.__file__))})
    print(counts, 'adopt', result['adopt'])
    (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'control', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    run(**vars(parser.parse_args()))

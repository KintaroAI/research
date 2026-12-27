"""Read-only F105 audit from F98 forecasts. No production scheduler or routing code."""
import argparse
import json
from math import log2
from pathlib import Path

import numpy as np


def close(x, y):
    assert np.shape(x) == np.shape(y)
    np.testing.assert_allclose(x, y, atol=2e-11, rtol=0, equal_nan=False)


def score(bits, prior, active):
    """Order all forecasts as the moving copy, unrelated learner and frozen parent."""
    x, y, z = prior
    loss = []
    for (child, other, parent), enabled in zip(
            np.exp2(-bits).tolist(), active.repeat(8).tolist(), strict=True):
        if enabled and not z:
            x = z = x / 2
        if not enabled:
            x, z = x + z, 0.
        x *= child
        y *= other
        z *= parent
        evidence = x + y + z
        loss.append(-log2(evidence))
        # Switch uniformly to a different available model, with total chance 1/256.
        jump = 1 / (512 if enabled else 256)
        x, y, z = ((255/256 * x + jump * (y + z)) / evidence,
                   (255/256 * y + jump * (x + z)) / evidence,
                   (255/256 * z + jump * (x + y)) / evidence if enabled else 0.)
    return np.array(loss), (x, y, z)


def replay(bits, state, never, patience, offset):
    """An accepted check grants one or two checks of remaining participation."""
    assert len(bits) % 32 == 0
    prior, credit = state
    blocks = len(bits)//8
    voting = np.empty(blocks, bool)
    checks = np.zeros(blocks, bool)
    for block in range(blocks):
        voting[block] = credit > 0
        if block % 4 == offset:  # All continuation boundaries are multiples of 32.
            checks[block] = True
            i = 8*block
            advantage = sum(never[i:i+8] - bits[i:i+8, 2])
            credit = patience if advantage > 8*.03 else max(0, credit-1)
    loss, prior = score(bits, prior, voting)
    return (prior, credit), (voting, checks, loss)


def audit_case(raw, control, trace, report, parent, prefix, swap):
    online = raw['reference_bits']
    assert online.shape == (prefix+512, 128, 3)
    order = [2, 1-parent, parent]
    stream = online[16:].reshape(-1, 3)[:, order]
    moving = raw['share_bits'][16:].reshape(-1, 3)
    np.testing.assert_array_equal(stream[:, :2], moving[:, [parent, 1-parent]])
    _, first = score(online[:16].reshape(-1, 3), (*raw['prior'], 0.), np.zeros(256, bool))
    start = (first[parent], first[1-parent], 0.)
    visits = {'G': raw['reference_ret_G'], 'S': raw['reference_ret_S'],
              'H': raw['reference_test_H'][:4096].reshape(32, 128, 3)}
    references = {}
    for name, on in [('never', False), ('always', True)]:
        losses, end = score(stream, start, np.full(len(stream)//8, on))
        ref = {'online': losses}
        close(losses, control[name+'_cost'])
        for k, rows in visits.items():
            ref[k] = np.stack([score(row[:, order], end, np.full(16, on))[0] for row in rows])
            close(ref[k], control[name+'_'+k+'_cost'])
        references[name] = ref
    base = references['never']
    if swap:
        assert base['G'].mean()-references['always']['G'].mean() > .03
    result = {}
    for patience, arm in enumerate(['one', 'two'], 1):
        totals = {k: [] for k in base}
        returns = []
        bills = {k: [] for k in base}
        for offset in range(4):
            final, timeline = replay(stream, (start, 0), base['online'], patience, offset)
            records = {'online': timeline}
            for k, rows in visits.items():
                audits = [replay(row[:, order], final, nv, patience, offset)[1]
                          for row, nv in zip(rows, base[k], strict=True)]
                records[k] = tuple(np.stack(xs) for xs in zip(*audits, strict=True))
            for k, (vote, check, loss) in records.items():
                dest = arm + '_' + k + '_'
                np.testing.assert_array_equal(vote, trace[dest+'active'][offset])
                np.testing.assert_array_equal(check, trace[dest+'check'][offset])
                close(loss, trace[dest+'loss'][offset])
                if patience == 1:
                    f100 = 'check' + str(offset*8) + ('_' if k == 'online' else '_'+k+'_')
                    np.testing.assert_array_equal(vote, control[f100+'active'])
                    close(loss, control[f100+'cost'])
                if k == 'online':
                    loss, vote, check = loss[-65536:], vote[-8192:], check[-8192:]
                if k == 'G':
                    returns.extend(vote)
                bills[k].append(8*np.count_nonzero(vote | check))
                totals[k].append(loss)
        always = dict(references['always'])
        always['online'] = always['online'][-65536:]
        gaps = {k: np.mean(rows) - always[k].mean() for k, rows in totals.items()}
        fraction = sum(bills['online'])/(4*65536)
        passed = max(gaps.values()) <= .03 and fraction <= .5
        for k, val in gaps.items():
            np.testing.assert_array_equal(bills[k], report[arm]['paid'][k])
            close(val, report[arm]['gaps'][k])
            close([row.mean() - always[k].mean() for row in totals[k]], report[arm]['by_phase'][k])
            measured = np.stack(totals[k])
            checkpoints = (measured.mean() if k == 'online' else
                           [measured[..., :n].mean() for n in [8, 32, 64, 128]])
            close(checkpoints, report[arm]['costs'][k])
        close(fraction, report[arm]['paid_fraction'])
        assert bool(passed) == report[arm]['passed']
        voting = np.repeat(returns, 8, axis=1)
        seen = np.logical_or.accumulate(voting, axis=1)
        extra = (np.stack(totals['G']) - always['G']).reshape(-1, 128)
        stages = [np.mean(extra * m) for m in (~seen, voting, seen & ~voting)]
        close(sum(stages), gaps['G'])
        close(stages, report[arm]['parts'])
        first = [np.flatnonzero(row)[0] if row.any() else -1 for row in voting]
        np.testing.assert_array_equal(first, report[arm]['first'])
        paused = int((seen & ~voting).any(axis=1).sum())
        assert paused == report[arm]['interrupted']
        result[arm] = dict(passed=int(passed), billed=sum(bills['online']),
                           loss=float(np.mean(totals['G'])), stages=stages,
                           woke=int(voting.any(axis=1).sum()), paused=paused)
    return result


def verify(source, control, out):
    if not __debug__:
        raise RuntimeError("Run the audit without Python optimization")
    original = json.loads((source/'summary.json').read_text())
    summary = json.loads((out/'summary.json').read_text())
    names = {f'{o}-{c}-{p}' for o in ('SG', 'GS') for c in ('plain', 'repeat', 'io') for p in (20, 40)}
    assert original['seed'] == 2701 and set(original['cases']) == set(summary['cases']) == names
    cases = {}
    for key in sorted(names):
        parameters = original['cases'][key]
        with (np.load(source/(key+'.npz')) as raw,
              np.load(control/'backup'/(key+'.npz')) as f100,
              np.load(out/'traces'/(key+'.npz')) as trace):
            cases[key] = audit_case(raw, f100, dict(trace), summary['cases'][key],
                                    parameters['arms']['reference']['parent'],
                                    parameters['prefix'], '-io-' in key)
    for arm in ('one', 'two'):
        passes = sum(item[arm]['passed'] for item in cases.values())
        forecasts = sum(item[arm]['billed'] for item in cases.values())
        swaps = [item[arm] for k, item in cases.items() if '-io-' in k]
        loss = np.mean([x['loss'] for x in swaps])
        stages = np.mean([x['stages'] for x in swaps], axis=0)
        woke, paused = (sum(x[k] for x in swaps) for k in ('woke', 'paused'))
        reported = summary['totals'][arm]
        assert (passes, forecasts, woke, paused) == tuple(
            reported[k] for k in ('passed', 'paid', 'voted', 'interrupted'))
        close(loss, reported['swap_G'][-1])
        close(stages, reported['parts'])
        print(f'{arm} passed {passes}/12, H forecasts {forecasts}/3145728, i/o G loss {loss:.9f}')
        print(f'{arm} voted on {woke}/512 G visits, interrupted on {paused}, gap by stage {stages}')
        if arm == 'one':
            assert (passes, forecasts, woke, paused) == (8, 1306296, 499, 226)
            baseline = loss
        else:
            assert summary['adopt'] == (passes == 12 and loss < baseline)
    print('Verified both schedules and losses for 12 streams, four offsets and 32 visits per skill.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'control', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    verify(**vars(parser.parse_args()))

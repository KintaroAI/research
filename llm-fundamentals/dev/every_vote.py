"""F108. Give every paid block a vote on the same causal schedules as F106."""
import argparse
import json
from pathlib import Path

import numpy as np

import access_backup as f100
import backup_patience as f105
import earlier_checks as f106

MATCH = 'bd20977fad53264aaf89e9f5149949ede57ec8431e8fec5c0efc70f93fc92bc2'
PAIRS = {'fixed': 'clock', 'lag': 'lag_all', 'recent': 'recent_all'}


def route(prob, raw, paid, parent):
    """Payment was committed from earlier pair losses. Mask all uncalled forecasts."""
    bits = np.zeros_like(raw)
    bits[:, :2] = raw[:, :2]
    mask = paid.repeat(8)
    bits[mask, 2] = raw[mask, 2]
    return f100.route(prob, bits, paid, parent)


def all_votes(data, checked):
    """Changing a vote can change later probabilities but never the next slot."""
    initial, stream, _, visits, parent = data
    result = checked.copy()
    for src in f106.SOURCES:
        paid = checked[src+'_paid']
        result[src+'_vote'] = paid
        result[src+'_ready'] = np.ones_like(paid)
        result[src+'_loss'] = np.empty_like(checked[src+'_loss'])
    priors = []
    for i in range(len(f106.PHASES)):
        losses, end = route(initial.prob, stream, checked['online_paid'][i], parent)
        result['online_loss'][i] = losses
        # Store the prior in sibling, unrelated model, frozen backup order.
        priors.append((end[parent], end[1-parent], end[2]))
        for skill, rows in visits.items():
            for j, (bits, _) in enumerate(rows):
                paid = checked[skill+'_paid'][i, j]
                result[skill+'_loss'][i, j] = route(end, bits, paid, parent)[0]
    return result, np.asarray(priors)


def replay(data, base, saved, expected, change):
    result = dict(change=change)
    records = {}
    clock = f106.check_baselines(data, base, change == 'io')
    for schedule, every in PAIRS.items():
        checked = f106.replay(data, schedule)
        actual, end = all_votes(data, checked)
        records[every+'_prior'] = end
        for field, values in checked.items():
            np.testing.assert_array_equal(values, saved[schedule+'_'+field])
            if field.endswith(('_paid', '_vote', '_loss')):
                records[schedule+'_'+field] = values
        for src in f106.SOURCES:
            records[every+'_'+src+'_loss'] = actual[src+'_loss']
            if every == 'clock':
                for field in ('loss', 'vote', 'paid'):
                    key = src+'_'+field
                    np.testing.assert_array_equal(actual[key], saved['clock_'+key])
                    np.testing.assert_array_equal(actual[key], clock[key])
            else:
                # No check can move at offset zero.
                np.testing.assert_array_equal(actual[src+'_loss'][0], clock[src+'_loss'][0])
        result[schedule] = f106.summarize(checked, base)
        result[every] = f106.summarize(actual, base)
        assert result[schedule] == expected[schedule]
        for src in f106.SOURCES:
            bill = result[every]['scores'][src]
            assert bill['votes'] == bill['paid'] == result[schedule]['scores'][src]['paid']
        if every == 'clock':
            assert result[every] == expected['clock']
    return result, records


def run(source, control, match, out):
    if not __debug__:
        raise RuntimeError('Run with Python assertions enabled')
    original = f105.checked(source, f100.MANIFEST)
    reference = f105.checked(control, f105.CONTROL)
    previous = f105.checked(match, MATCH)
    f98 = json.loads(original('summary.json').read_text())
    prior = json.loads(previous('summary.json').read_text())
    assert prior['source'] == f100.MANIFEST and prior['control'] == f105.CONTROL
    assert prior['seed'] == f98['seed'] == 2701
    assert f98['cases'].keys() == prior['cases'].keys()
    if (out/'summary.json').exists():
        raise FileExistsError(out)
    folder = out/'traces'
    folder.mkdir(parents=True, exist_ok=False)
    cases, returns = {}, {}
    for name, config in f98['cases'].items():
        with np.load(original(name+'.npz')) as raw:
            inputs = f105.inputs(raw, config)
        with (np.load(reference('backup/'+name+'.npz')) as base,
              np.load(previous('traces/'+name+'.npz')) as old):
            case, trace = replay(inputs, dict(base), old, prior['cases'][name], config['change'])
        cases[name] = case
        np.savez_compressed(folder/(name+'.npz'), **trace)
        if config['change'] == 'io':
            for arm in (*PAIRS, *PAIRS.values()):
                returns.setdefault(arm, []).append(trace[arm+'_G_loss'].mean(axis=(0, 2)))
        print(name, {a: round(case[a]['scores']['G']['gap'], 6) for a in PAIRS.values()})
    totals = {arm: f106.totals(cases, arm) for arm in returns}
    for arm, expected in prior['totals'].items():
        assert totals[arm] == expected
    for arm, values in returns.items():
        assert np.shape(values) == (4, 32)
        totals[arm]['passages'] = np.mean(values, axis=0).tolist()
    def loss(arm):
        return totals[arm]['costs'][-1]
    timing = loss('recent_all') < min(loss('clock'), loss('lag_all'))
    adopt = timing and loss('recent_all') < loss('recent') and totals['recent_all']['passed'] == 12
    report = dict(seed=2701, phases=f106.PHASES, cuts=f106.CUTS, source=f100.MANIFEST,
                  control=f105.CONTROL, match=MATCH, cases=cases, totals=totals,
                  timing=timing, adopt=adopt, files={p.name: f100.digest(p) for p in map(
                      Path, (__file__, f100.__file__, f105.__file__, f106.__file__))})
    for arm, metrics in totals.items():
        print(arm, 'G after swap', metrics['costs'], 'wait', metrics['wait'],
              'passed', metrics['passed'])
    print('Timing criterion', timing, 'adopt', adopt)
    (out/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'control', 'match', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    run(**vars(parser.parse_args()))

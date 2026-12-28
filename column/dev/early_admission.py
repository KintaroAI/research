"""C60. Test earlier replacement under the same four-slot and 39-replacement budgets."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from admission_page import page
from discover_groups import Bank, CUTS, evaluate, execute, transform
from limited_memory import SOURCE, WINDOWS, evaluate_history, learn, permutation
from uneven_exploration import explore


REFERENCE = {
    'evidence.json': '89ca0a71c5a31409c3d1c4d57372ea7f9818fbfe7cededa1e3b3a34cad31b497',
    'summary.json': 'a31c7b7e701b969f4bcac22d451133494bb86d31e1e9701922ffa707fd353121',
}
SCHEDULES = {'Merit': ('Merit', 32), 'Early': ('Merit', 16),
             'Clock': ('Clock', 32), 'Early clock': ('Clock', 16), 'Full': ('Full', 32)}
SAMPLE = 16


def fresh(base, seed):
    """C37 sampling with a new path and hidden start stream on the same open tiles."""
    assert seed in (2, 3) and base['seed'] == seed-2
    skills, buttons, tiles = base['skills'], base['buttons'], base['tiles']
    paths = explore(seed, CUTS[-1])
    trials = [(p, x) for p, (_, x) in zip(paths, base['trials'], strict=True)]
    cues = {}
    for i, name in enumerate('uvwq'):
        target = base['cues'][name]['target']
        rng = Random(37000 + seed*10 + i)
        starts, bits, snapshots = [], [], {}
        pooled = Bank(skills, 'Pooled')  # Unrestricted C37 reference for Full.
        for t, (path, tile) in enumerate(trials, 1):
            start = rng.randrange(7-len(target))
            replaced = path[:start] + target + path[start+len(target):]
            button = execute(skills, path+'C', tile)[-1]
            hit = int(button == transform(tile, replaced+'C', buttons))
            starts.append(start)
            bits.append(hit)
            pooled.record(path, hit)
            if t in CUTS:
                snapshots[str(t)] = {'Pooled': pooled.selection()}
        winner = snapshots[str(CUTS[-1])]['Pooled']['winner']
        cues[name] = dict(target=target, starts=starts, hits=bits, snapshots=snapshots,
                          tests={'Pooled': evaluate(skills, tiles, winner)})
    return dict(seed=seed, trials=trials, cues=cues, skills=skills, buttons=buttons, tiles=tiles)


def timeline(skills, target, blocks):
    """Scorer only. The target never enters the bank or its replacement decisions."""
    grid = permutation(skills, target)
    def correct(word):
        return len(word) == len(target) and permutation(skills, word) == grid
    status = []
    for block in blocks:
        if correct(block['winner']):
            status.append('won')
        elif any(correct(s[0]) for s in block['slots']):
            status.append('stored')
        else:
            status.append('absent')
    first = next((i*SAMPLE for i, v in enumerate(status, 1) if v == 'won'), None)
    losses = [i*SAMPLE for i, (a, b) in enumerate(zip(status, status[1:]), 2)
              if a == 'won' and b == 'stored']
    return dict(status=status, first_win=first, lost_vote=losses)


def totals(items):
    out = {}
    for t in map(str, CUTS):
        rows = [s['snapshots'][t] for s in items]
        result = {k: sum(s[k] for s in rows) for k in ('present', 'literal', 'effect', 'recovered')}
        result['unique'] = sum(s['ties'] == 1 for s in rows)
        result.update({k: sum(s['scores'][k] for s in rows) for k in rows[0]['scores']})
        out[t] = result
    out.update(costs=sum((Counter(s['costs']) for s in items), Counter()),
               payload=sum(s['payload'] for s in items), changes=sum(s['changes'] for s in items),
               wait=sum(s['admitted'][0]-1 if s['admitted'] else CUTS[-1] for s in items),
               never=sum(not s['admitted'] for s in items),
               evicted=sum(len(s['evicted']) for s in items),
               lost_vote=sum(len(s['lost_vote']) for s in items),
               wins=sum(s['status'].count('won') for s in items))
    return out


def decision(arms):
    early, merit = arms['Early'], arms['Merit']
    faster = (early['wait'] < merit['wait'] and
              all(early['256'][k] > merit['256'][k] for k in ('recovered', 'transfer')))
    kept = all(early['640'][k] >= merit['640'][k] for k in ('recovered', 'transfer'))
    def perfect(row):
        return (row['unique'] == row['recovered'] == 4 and row['transfer'] == 1536
                and row['gC'] == 768 and row['board'] == row['donor'] == 2304)
    match = all(perfect(arms[k]['1280']) for k in ('Early', 'Full'))
    lead = early['1280']['transfer'] > arms['Early clock']['1280']['transfer']
    return dict(faster=faster, kept=kept, match=match, beat_clock=lead,
                adopt=faster and kept and match and lead)


def check_control(skills, record, summary, original, scores):
    """Project the 16-trial audit onto the exact original C38 read times."""
    blocks = record['blocks'][1::2]
    assert dict(record, blocks=blocks) == original
    leaders = [(len(b['winner']), permutation(skills, b['winner'])) for b in blocks]
    changes = sum(a != b for a, b in zip(leaders, leaders[1:]))
    assert {k: summary[k] if k != 'changes' else changes for k in scores} == scores


def analyze(row, control, baseline):
    seed, skills = row['seed'], row['skills']
    paths = [p for p, _ in row['trials']]
    assert len(paths) == 1280 and len(row['tiles']) == 192 and len(row['cues']) == 4
    records, report = {}, {}
    for name, cue in row['cues'].items():
        target = cue['target']
        wanted = permutation(skills, target)
        seen = next(t for t, p in enumerate(paths, 1) if any(
            j-i == len(target) and permutation(skills, p[i:j]) == wanted for i, j in WINDOWS))
        records[name] = dict(starts=cue['starts'], hits=cue['hits'], rules={})
        report[name] = dict(target=target, first_seen=seen, rules={})
        for arm, (rule, interval) in SCHEDULES.items():
            rec = learn(skills, rule, seed, paths, cue['hits'], interval=interval,
                        replacements=39, record_every=SAMPLE)
            if rule != 'Full':
                assert rec['costs']['evictions'] == 39 and rec['costs']['admissions'] == 43
                assert rec['payload'] == 188
            stats = evaluate_history(row, cue, rule, rec, record_every=SAMPLE)
            stats.update(timeline(skills, target, rec['blocks']))
            rec['tests']['grid'] = list(rec['tests']['grid'])
            if seed < 2 and arm in ('Merit', 'Clock', 'Full'):
                check_control(skills, rec, stats, control[name][arm],
                              baseline['cues'][name]['rules'][arm])
            records[name]['rules'][arm] = rec
            report[name]['rules'][arm] = stats
    arms = {a: totals([r['rules'][a] for r in report.values()]) for a in SCHEDULES}
    return (dict(seed=seed, paths=paths, cues=records),
            dict(seed=seed, cues=report, totals=arms, decision=decision(arms)))


def checked(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'Input archive mismatch at {path}')
    return json.loads(raw)


def run(source, control, out):
    if not __debug__:
        raise RuntimeError('Enable assertions')
    originals = checked(source/'evidence.json', SOURCE)
    evidence, scores = [checked(control/k, v) for k, v in REFERENCE.items()]
    assert [r['seed'] for r in originals] == [r['seed'] for r in scores] == [0, 1]
    assert len(evidence) == 2
    out.mkdir(parents=True, exist_ok=False)
    rows = originals + [fresh(r, r['seed']+2) for r in originals]
    traces, summary = [], []
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(analyze, row, evidence[i], scores[i]) if i < 2
                else pool.submit(analyze, row, None, None) for i, row in enumerate(rows)]
        for job in jobs:
            trace, report = job.result()
            print(report['seed'], report['decision'])
            for arm, r in report['totals'].items():
                print(arm, 'wait', r['wait'], 'never', r['never'], 'evicted', r['evicted'],
                      'operations and transfer', [(r[t]['recovered'],r[t]['transfer'])
                                                  for t in map(str, CUTS)], flush=True)
            traces.append(trace)
            summary.append(report)
    print('Adopt', all(r['decision']['adopt'] for r in summary))
    (out/'evidence.json').write_text(json.dumps(traces, separators=(',', ':'), allow_nan=False)+'\n')
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    (out/'comparison.html').write_text(page(summary, traces, rows))
    with (out/'SHA256SUMS').open('x') as manifest:
        for filename in ('evidence.json', 'summary.json', 'comparison.html'):
            print(sha256((out/filename).read_bytes()).hexdigest(), ' '+filename, file=manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'control', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    run(**vars(parser.parse_args()))

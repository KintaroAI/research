"""C65. Learn a pair for XOR with the same ballots and checks as C34."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import four_links as four
import learned_neighbors as base
from noisy_feedback import FUNCTIONS

HISTORY = {'summary':'1fb6d45d50e28fa25eae7a66abc290201e7d08150312a8f797e7aaa73814b8ce',
           'evidence':'2a1b6d63cccc710c3992391a74ec55b058db7dbdfb43965166c496274f34d60f'}
SEEDS = (6501,6502)
TASKS = ('Rhythm','Fair','AND','Hidden')
POLICIES = ('Adjusted','Lag',*base.ARMS[1:])


def generate(seed, layout, task, probe=None):
    """Keep C34's exact random draws, including the unused ring."""
    rng = Random(f"{'test' if probe else 'learn'}-{seed}")
    for t in range(base.TEST if probe else base.END):
        high = (t//16)%2
        copies, rhythm = probe or (t < base.BREAK, task != 'Fair')
        draw = [rng.randrange(32) for _ in range(32)]
        x, y = base.scene(draw,layout,high,copies,rhythm,False)
        if task != 'AND':
            if task == 'Hidden':
                ring = [int(z < (8+16*high if rhythm else 16)) for z in draw[24:]]
            else:
                ring = [x[k] for k in layout[:8]]
            y = [a ^ b for a,b in zip(ring,ring[1:]+ring[:1])]
        yield x, y


def delayed(cfg, rows):
    """Only the preceding scene sets the common group for this example."""
    nets = [base.Contest() for _ in range(8)]
    sorters = [base.Sorter() for _ in nets]
    trace, snapshots = [[] for _ in nets], {}
    high = False
    for t,(x,y) in enumerate(rows,1):
        for j,net in enumerate(nets):
            guess, state = net.predict(x,2)
            report = net.feedback(guess == y[j])
            trace[j].append(state)
            if t <= base.SORT:
                for bit,bins in zip(x,sorters[j].bins,strict=True):
                    bins[high][2*bit+report] += 1
        if t < base.SORT:
            high = sum(x) > 12
        if t == base.SORT:
            ranking = [s.order() for s in sorters]
            links = four.select('Adjusted',cfg,ranking)
            scores = [dict(Lag=r['Adjusted'],Raw=r['Raw']) for r in ranking]
            for net,group in zip(nets,links,strict=True):
                net.connect(group)
        if t in (base.BREAK,base.END):
            snapshots[str(t)] = [net.state() for net in nets]
    return dict(scores=scores,links=links,trace=trace,snapshots=snapshots)


def diagnose(rows, layout, records):
    """Evaluator only. Keep the sign of n times covariance in each stratum."""
    traces = []
    for j in range(8):
        a,b = j,(j+1)%8
        pair = [layout[a],layout[b]]
        copies = [layout[a+8],layout[b+8]]
        diagnostics = []
        for sender,twin in zip(pair,copies,strict=True):
            data = {k:[[0]*4,[0]*4] for k in ('Adjusted','Lag','Phase','NoTwin','Neither')}
            for t,(x,y) in enumerate(rows[:base.SORT]):
                total = sum(x)
                groups = dict(Adjusted=total-x[sender] >= 12,
                              Lag=t > 0 and sum(rows[t-1][0]) > 12,
                              Phase=(t//16)%2,
                              NoTwin=total-x[sender]-x[twin] > 11,
                              Neither=total-sum(x[h] for h in pair+copies) > 10)
                for key,group in groups.items():
                    data[key][group][2*x[sender]+y[j]] += 1
            signed = {k:[(a*d-b*c)/max(1,a+b+c+d) for a,b,c,d in bins]
                      for k,bins in data.items()}
            for arm in ('Adjusted','Lag'):
                assert sum(map(abs,signed[arm])) == records[arm]['scores'][j][arm][sender]
            diagnostics.append(dict(sender=sender,copy=twin,signed=signed))
        traces.append(diagnostics)
    return traces


def recovery(record, layout, j, table):
    """Count consecutive correct pair and table states back from the endpoint."""
    a,b = j,(j+1)%8
    expected = {layout[a],layout[b]}
    aligned = [{layout[a+i],layout[b+k]} for i in (0,8) for k in (0,8)]
    at_break = record['snapshots']['384'][j]
    first = set(base.PAIRS[at_break[0]])
    alias = first in aligned and first != expected and at_break[1] == table
    states = [(active[0],votes) for active,votes,*_ in record['trace'][j][384:]]
    states.append(tuple(record['snapshots']['640'][j][:2]))
    last = max((t for t,(idx,votes) in enumerate(states)
                if set(base.PAIRS[idx]) != expected or votes != table),default=-1)
    return dict(alias=alias,retained=expected.issubset(record['links'][j]),
                recovery=last+1 if last<256 else None)


def evaluate(record, cfg, rows, probes, task):
    # Use C32's rule-independent answers. Its built-in recovery test is AND only.
    stats, outcomes = base.summarize(record,cfg,rows,probes,True)
    for j,item in enumerate(stats['receivers']):
        if task != 'Hidden':
            item.update(recovery(record,cfg['layout'],j,'0001' if task=='AND' else '0110'))
        final = record['snapshots']['640'][j]
        item['fair'] = sum(base.answers(x,y[j],final)[0] for x,y in probes['broken_fair'])
    return stats, outcomes


def comparisons(stats, calls):
    checks = {}
    for arm in ('Adjusted','Lag'):
        checks[arm] = {}
        for other in POLICIES:
            if other == arm:
                continue
            strict = [(x,y) for (x,tie),(y,other_tie) in zip(calls[arm],calls[other],strict=True)
                      if not tie and not other_tie]
            left = sum(x for x,_ in strict)
            right = sum(y for _,y in strict)
            def fair(k):
                return stats[k]['probes']['after']['broken_fair']['errors']
            checks[arm][other] = dict(n=len(strict),left=left,right=right,
                live=stats[arm]['broken']['errors'] < stats[other]['broken']['errors'],
                strict=left < right,fair=fair(arm)<fair(other))
    return checks


def decide(cases):
    decision = {}
    for task in ('Rhythm','Fair','AND'):
        rows = [cases[f'{s}-{task}'] for s in SEEDS]
        result = decision[task] = {}
        for arm in ('Adjusted','Lag'):
            def wins(other):
                return all(row['checks'][arm][other][k] for row in rows for k in ('live','strict','fair'))
            passed = {k:wins(k) for k in POLICIES if k != arm}
            def kept(row,key):
                return sum(d['retained'] for d in row['stats'][key]['receivers'])
            retention = all(kept(r,arm)>=6 and kept(r,arm)>kept(r,'Raw') for r in rows)
            result[arm] = dict(beats=passed,retention=retention,passed=passed['Raw'] and retention)
    signs = []
    for seed in SEEDS:
        pairs = cases[f'{seed}-Rhythm']['diagnostics']
        signs.append(sum(x['signed']['Phase'][0]>0>x['signed']['Phase'][1] for p in pairs for x in p))
    decision['positive_then_negative'] = signs
    decision['external'] = (decision['Rhythm']['Lag']['passed'] and
                            not decision['Fair']['Lag']['passed'] and min(signs)>=12)
    decision['adjusted_on_null'] = decision['Fair']['Adjusted']['passed']
    return decision


def trial(spec):
    seed, task = spec
    legacy = seed in base.SEEDS
    name = f'{seed}-visible-{task}' if legacy else f'{seed}-{task}'
    cfg = four.setup(seed)
    rule = 'AND' if legacy else task
    rows = list(generate(seed,cfg['layout'],rule))
    probes = {f'{c}_{r}':list(generate(seed,cfg['layout'],rule,(copy,rhythm)))
              for copy,c in enumerate(('broken','aligned'))
              for rhythm,r in enumerate(('fair','rhythm'))}
    records, stats, calls, cpu = {}, {}, {}, {}
    for arm in base.ARMS if legacy else POLICIES:
        start = process_time()
        rec = delayed(cfg,rows) if arm=='Lag' else four.train(arm,cfg,rows,task=='flips')
        cpu[arm] = process_time()-start
        records[arm] = rec
        if legacy:
            stats[arm],calls[arm] = base.summarize(rec,cfg,rows,probes,False)
        else:
            stats[arm],calls[arm] = evaluate(rec,cfg,rows,probes,task)
        if arm != 'Wide':
            for j,scores in enumerate(rec['scores']):
                reference = records['Adjusted']
                assert scores['Raw'] == reference['scores'][j]['Raw']
                assert rec['trace'][j][:128] == reference['trace'][j][:128]
    summary = dict(stats=stats)
    if not legacy:
        summary.update(checks=comparisons(stats,calls),
                       diagnostics=[] if rule=='Hidden' else diagnose(rows,cfg['layout'],records))
    evidence = dict(config=cfg,training=base.encode(rows),records=records,
                    tests={k:base.encode(v) for k,v in probes.items()})
    print('Scored',name,flush=True)
    return name,summary,evidence,cpu


def page(summary, cases):
    compact = {}
    for name,case in cases.items():
        if 'visible' in name:
            continue
        traces = {}
        for arm,rec in case['records'].items():
            scores = [s[arm] for s in rec['scores']] if arm in ('Adjusted','Lag','Raw') else []
            traces[arm] = dict(links=rec['links'],scores=scores,
                frames=[[[active[0],votes,low] for active,votes,low,_ in tr[384:]] for tr in rec['trace']])
        compact[name] = dict(layout=case['config']['layout'],rows=case['training'][384:],
                             traces=traces,results=summary['cases'][name])
    template = Path(__file__).with_suffix('.html.in').read_text()
    return template.replace('__DATA__',base.data(compact)).replace('__PAIRS__',base.data(base.PAIRS))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    assert {(0,1,1,0),(0,0,0,1)} <= FUNCTIONS
    if args.out.exists():
        raise FileExistsError(args.out)
    pinned = {}
    for key,expected in HISTORY.items():
        raw = (args.base/(key+'.json')).read_bytes()
        assert sha256(raw).hexdigest() == expected
        pinned[key] = json.loads(raw)['cases']
    specs = [(seed,k) for seed in base.SEEDS for k in ('clean','flips')]
    specs += [(seed,k) for seed in SEEDS for k in TASKS]
    cases, evidence, cpu = {}, {}, {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for name,result,trace,times in pool.map(trial,specs):
            if 'visible' in name:
                assert result['stats'] == pinned['summary'][name]['stats']
                assert trace == pinned['evidence'][name]
            cases[name], evidence[name], cpu[name] = result, trace, times
    summary = dict(cases=cases,decision=decide(cases))
    files = {'summary.json':json.dumps(summary,indent=2,allow_nan=False)+'\n',
             'evidence.json':base.data(evidence)+'\n','cpu.json':json.dumps(cpu,indent=2)+'\n',
             'comparison.html':page(summary,evidence)}
    args.out.mkdir(parents=True)
    hashes = []
    for name,content in files.items():
        (args.out/name).write_text(content)
        hashes.append(f'{sha256(content.encode()).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(hashes))
    print('C34 visible records matched exactly. Decisions',summary['decision'])


if __name__ == '__main__':
    main()

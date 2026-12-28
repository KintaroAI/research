"""C68. Revise sender lists while keeping only the surviving pair histories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import process_time

import single_partner as source
from single_partner import base, four, prior

BLOCKS = dict(earlier=(6501,6502,6601,6602),fresh=(6801,6802))
ARMS = ('Cumulative','Permanent','Window','Raw','Open')
DATES = (128,256,384,512)
PINS = {'summary':'0019cc09bb9dedfdc35c87cd00033fb7bf7445e84c8241ff7a43af9cace4ad9b',
        'evidence':'e504e4c78bcdec40a815f81a26337c1c1f2613b35d1d91037e58a0e005f854a3'}


class Revisable(base.Contest):
    def reopen(self, senders):
        assert self.pending is None and sorted(set(senders)) == senders and len(senders)==4
        keep = {base.INDEX[p] for p in combinations(senders,2)}
        for k in self.cells.keys()-keep:
            del self.cells[k], self.keys[k]
        for k in keep-self.cells.keys():
            self.cells[k] = base.Local(True)
            self.keys[k] = self.priority(self.cells[k])
        # Restore canonical order for all priority and challenger ties.
        self.connect(senders)

    def digest(self):
        """Audit all resident votes without making them available for later use."""
        histories = [[i,v.counts,v.entries(),v.seen,bool(v.retired),v.balance,self.keys[i]]
                     for i,v in self.cells.items()]
        return sha256(base.data(histories).encode()).hexdigest()


def observe(nets):
    return dict(leaders=[net.state() for net in nets],digests=[net.digest() for net in nets])


def train(arm, rows):
    """Predict, receive a correctness bit, then consider revising future eligibility."""
    assert arm in ARMS and len(rows)==640
    nets = [Revisable() for _ in range(8)]
    sorters = [base.Sorter() for _ in nets]
    traces, stages = [[] for _ in nets], {}
    elapsed = 0.
    counts, sorts = 0,0
    peak = max(len(n.cells) for n in nets)
    for start in range(0,640,128):
        t = start+128
        begin = process_time()
        for x,y in rows[start:t]:
            if sorters:
                activity = sum(x)
            for j,net in enumerate(nets):
                guess,record = net.predict(x,2)
                answer = net.feedback(guess==y[j])
                if sorters:
                    sorters[j].observe(x,answer,activity)
                    counts += len(x)
                traces[j].append(record)
        elapsed += process_time()-begin
        before = observe(nets)
        if t==640:
            break
        begin = process_time()
        scores = [s.order() for s in sorters]
        lists = four.select('Raw' if arm=='Raw' and t>128 else 'Adjusted',{},scores)
        sorts += len(lists)
        if arm=='Open':
            links = [list(range(24)) for _ in nets]
        elif arm!='Permanent' or t==128:
            links = lists
            for net,keep in zip(nets,links,strict=True):
                net.reopen(keep)
        if t==512:
            sorters.clear()
        elif arm=='Window':
            for sorter in sorters:
                for bins in sorter.bins:
                    for values in bins:
                        values[:] = [0]*4
            del sorter,bins,values
        elapsed += process_time()-begin
        size = {len(n.cells) for n in nets}
        assert size=={276 if arm=='Open' else 6}
        stages[str(t)] = dict(before=before,after=observe(nets),scores=scores,links=links,
                              pairs=size.pop(),sender_bins=192 if sorters else 0)
    return dict(trace=traces,stages=stages,end=before,
                budget=dict(counts=counts,sorts=sorts,peak=peak,
                            calls=sum(len(h[0]) for log in traces for h in log))),elapsed


def split(record, j, t):
    """State right after the current decision through just before the next one."""
    start = record['stages'][str(t)]
    end = record['stages'][str(t+128)]['before'] if t<512 else record['end']
    states = [[ids[0],table,low,constant] for ids,table,low,constant in record['trace'][j][t:t+128]]
    assert states[0]==start['after']['leaders'][j]
    return states+[end['leaders'][j]]


def access(record, j, t, layout):
    expected = tuple(sorted((layout[j],layout[(j+1)%8])))
    pair = base.INDEX[expected]
    stage = record['stages'][str(t)]
    available = set(expected)<=set(stage['links'][j])
    def exact(state):
        return state[0]==pair and state[1]=='0110'
    checks = [i for i,(ids,*_) in enumerate(record['trace'][j][t:t+128],1) if pair in ids]
    solved = [exact(state) for state in split(record,j,t)]
    stable = 1+max((i for i,v in enumerate(solved) if not v),default=-1)
    assert available or (not checks and not any(solved))
    return dict(available=available,before=exact(stage['before']['leaders'][j]),
                immediate=solved[0],end=solved[-1],checks=len(checks),
                first_check=min(checks,default=None),
                first=solved.index(True) if any(solved) else None,
                stable=stable if stable<=128 else None)


def evaluate(record, rows, probe, layout, hidden):
    live = []
    for j,history in enumerate(record['trace']):
        live.append([base.answers(x,y[j],[ids[0],*rest]) for (x,y),(ids,*rest)
                     in zip(rows,history,strict=True)])
    def evaluate_state(state):
        return [[base.answers(x,y[j],leader) for x,y in probe]
                for j,leader in enumerate(state['leaders'])]
    frozen = {}
    for t,stage in record['stages'].items():
        for side in ('before','after'):
            frozen[t+'-'+side] = evaluate_state(stage[side])
    frozen['640'] = evaluate_state(record['end'])
    def period(a,b):
        return [v for h in live for v in h[a:b]]
    late = period(384,640)
    result = dict(blocks=[base.totals(period(k,k+128)) for k in range(0,640,128)],
                  lifetime=base.totals(period(0,640)),late=base.totals(late),
                  frozen={k:base.totals([v for h in histories for v in h]) for k,histories in frozen.items()},
                  receivers=[])
    for j,h in enumerate(live):
        detail = dict(errors=[sum(v[0] for v in h[k:k+128]) for k in range(0,640,128)],
            frozen={k:sum(v[0] for v in histories[j]) for k,histories in frozen.items()},
            access=[] if hidden else [access(record,j,t,layout) for t in DATES])
        result['receivers'].append(detail)
    return result,dict(late=late,final=[v for h in frozen['640'] for v in h])


def compare(current, other):
    def flips(pairs):
        return dict(n=len(pairs),saved=sum(b[0] and not a[0] for a,b in pairs),
                    lost=sum(a[0] and not b[0] for a,b in pairs),
                    current=sum(a[0] for a,b in pairs),other=sum(b[0] for a,b in pairs))
    late = list(zip(current['late'],other['late'],strict=True))
    return dict(late=flips(late),strict=flips([(a,b) for a,b in late if a[1]==b[1]==0]),
                final=flips(list(zip(current['final'],other['final'],strict=True))))


def decide(scores):
    blocks = {}
    for name,seeds in BLOCKS.items():
        rows = [scores[f'{s}-Independent'] for s in seeds]
        hidden = [scores[f'{s}-Hidden'] for s in seeds]
        def advantage(cases, arm, open_test=False):
            diff = sum(r['stats']['Cumulative']['lifetime']['errors']-
                       r['stats'][arm]['lifetime']['errors'] for r in cases)
            deltas = {key:sum(r['comparisons'][arm][key]['lost']-
                              r['comparisons'][arm][key]['saved'] for r in cases)
                      for key in ('late','strict','final')}
            if open_test:
                return max(diff,deltas['late'],deltas['final'])<=0
            return max(diff,*deltas.values())<0
        wins = {arm:advantage(rows,arm) for arm in ARMS[1:]}
        safe = all(r['comparisons']['Permanent'][k]['lost']<=r['comparisons']['Permanent'][k]['saved']
                   for r in rows for k in ('late','final'))
        enough = all(sum(q['access'][-1]['end'] for q in r['stats']['Cumulative']['receivers'])>=6
                     for r in rows)
        blocks[name] = dict(wins=wins,safe=safe,enough=enough,
            hidden=all(advantage(hidden,k) for k in ARMS[1:-1]),matches_open=advantage(rows,'Open',True))
    rows = list(blocks.values())
    restricted = all(b['safe'] and b['enough'] and all(b['wins'][a] for a in ARMS[1:-1])
                     for b in rows) and not all(b['hidden'] for b in rows)
    return dict(blocks=blocks,restricted=restricted,replace_open=restricted and all(b['matches_open'] for b in rows))


def trial(spec):
    seed,task = spec
    cfg = four.setup(seed)
    layout, hidden = cfg['layout'],task=='Hidden'
    rows = list(source.independent(seed,layout,hidden))
    probe = list(prior.generate(seed,layout,'Hidden' if hidden else 'Fair',(False,False)))
    stats, logs, calls, times = {}, {}, {}, {}
    for arm in ARMS:
        record,times[arm] = train(arm,rows)
        logs[arm] = record
        stats[arm],calls[arm] = evaluate(record,rows,probe,layout,hidden)
        for h,first in zip(record['trace'],logs['Cumulative']['trace'],strict=True):
            stop = 128 if arm=='Open' else 256
            assert h[:stop]==first[:stop]
    comparisons = {k:compare(calls['Cumulative'],calls[k]) for k in ARMS[1:]}
    evidence = dict(layout=layout,training=base.encode(rows),test=base.encode(probe),records=logs)
    print(seed,task,'final errors',*[f"{k} {r['frozen']['640']['errors']}" for k,r in stats.items()],flush=True)
    return f'{seed}-{task}',dict(stats=stats,comparisons=comparisons),evidence,times


def controls(folder,summary,cases):
    for k,digest in PINS.items():
        raw = (folder/(k+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==digest
        original = json.loads(raw)
        for seed in BLOCKS['earlier']:
            for task in ('Independent','Hidden'):
                name = f'{seed}-{task}'
                case = cases[name]
                for arm,prev in (('Permanent','Adjusted'),('Open','Open')):
                    info = summary[name]['stats'][arm]
                    rec = case['records'][arm]
                    if k=='evidence':
                        old = original[name]
                        assert old['training']==case['training'] and old['tests']['broken_fair']==case['test']
                        hist = old['records'][prev]
                        assert rec['trace']==hist['trace'] and rec['stages']['128']['scores']==hist['scores']
                        assert all(stage['links']==hist['links'] for stage in rec['stages'].values())
                        assert rec['end']['leaders']==hist['snapshots']['640']
                        assert rec['stages']['384']['after']['leaders']==hist['snapshots']['384']
                    else:
                        old = original['cases'][name]
                        stats = old['stats'][prev]
                        assert info['late']==stats['broken'] and info['blocks'][0]==stats['calibration']
                        assert all(info['blocks'][1][x]+info['blocks'][2][x]==v for x,v in stats['acquire'].items())
                        for n,errors in old['progress'][prev]['frozen'].items():
                            label = n if n=='640' else n+'-after'
                            assert [r['frozen'][label] for r in info['receivers']]==errors


def page(cases,summary):
    out = {}
    for name,case in cases.items():
        if name.endswith('Hidden'):
            continue
        data = {}
        for arm,record in case['records'].items():
            data[arm] = dict(links=[v['links'] for v in record['stages'].values()],
                trace=[[[ids[0],votes] for ids,votes,*_ in h[128:]] for h in record['trace']])
        out[name.split('-')[0]] = dict(layout=case['layout'],rows=case['training'][128:],
                                      methods=data,report=summary[name]['stats'])
    html = Path(__file__).with_suffix('.html.in').read_text()
    return html.replace('__DATA__',base.data(out)).replace('__PAIRS__',base.data(base.PAIRS))


def main():
    if not __debug__:
        raise RuntimeError('Require assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    seeds = [s for v in BLOCKS.values() for s in v]
    summaries, cases, cpu = {}, {}, {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for name,score,case,cost in pool.map(trial,[(s,k) for s in seeds for k in ('Independent','Hidden')]):
            summaries[name],cases[name],cpu[name] = score,case,cost
    controls(args.base,summaries,cases)
    report = dict(cases=summaries,decision=decide(summaries))
    files = {'summary.json':json.dumps(report,indent=2,allow_nan=False)+'\n',
             'evidence.json':base.data(cases)+'\n','cpu.json':json.dumps(cpu,indent=2)+'\n',
             'comparison.html':page(cases,summaries)}
    args.out.mkdir(parents=True)
    checksums = []
    for filename,content in files.items():
        (args.out/filename).write_text(content)
        checksums.append(f'{sha256(content.encode()).hexdigest()}  {filename}\n')
    (args.out/'SHA256SUMS').write_text(''.join(checksums))
    print('C66 controls matched. Decisions',report['decision'])


if __name__=='__main__':
    main()

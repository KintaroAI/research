"""C69. Reserve two positions only for a locally consistent pair."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import reopen_links as core
from reopen_links import base, source, four, prior

PINS = {'summary':'c1f411c09ebb9753d2e03e2e09f823400012da0fdd85eba89ead1dcd889248a8',
        'evidence':'b16edcb66f38fc468e67b93549ce060176fafbc02df0ee59b888c7dcef8d1c3b'}
BLOCKS = dict(earlier=(6501,6502,6601,6602,6801,6802),fresh=(6901,6902))
ARMS = ('Support','Cumulative','Always','Open')
TASKS = ('Static','Changed','Hidden')


def reserve(net, scores, arm):
    """Only votes that belong to the present leader can justify the exception."""
    leader = net.cells[net.lead]
    contradictions = leader.minimum()
    supported = contradictions==0 and all(sum(bins)>0 for bins in leader.counts)
    ranked = sorted(range(24),key=scores.__getitem__,reverse=True)
    fixed = arm=='Always' or (arm=='Support' and supported)
    keep = list(base.PAIRS[net.lead]) if fixed else []
    keep.extend([i for i in ranked if i not in keep][:4-len(keep)])
    if arm=='Open':
        keep = list(range(24))
    return sorted(keep),dict(seen=leader.seen,errors=contradictions,supported=supported,
                             reserved=fixed,override=fixed and set(keep)!=set(ranked[:4]))


def train(arm,rows):
    assert arm in ARMS and len(rows)==640
    nets = [core.Revisable() for _ in range(8)]
    sorters = [base.Sorter() for _ in nets]
    trace, stages, decisions = [[] for _ in nets],{},{}
    seconds = 0.
    counts = sorts = 0
    for start in range(0,640,128):
        begin = process_time()
        for x,y in rows[start:start+128]:
            if sorters:
                activity = sum(x)
            for j,net in enumerate(nets):
                prediction,record = net.predict(x,2)
                report = net.feedback(prediction==y[j])
                if sorters:
                    sorters[j].observe(x,report,activity)
                    counts += len(x)
                trace[j].append(record)
        seconds += process_time()-begin
        t = start+128
        before = core.observe(nets)
        if t==640:
            break
        begin = process_time()
        scores = [s.order() for s in sorters]
        if t==128:
            ranked = four.select('Adjusted',{},scores)
            links = [list(range(24)) for _ in nets] if arm=='Open' else ranked
        else:
            plans = [reserve(n,s['Adjusted'],arm) for n,s in zip(nets,scores,strict=True)]
            links = [p[0] for p in plans]
            decisions[str(t)] = [p[1] for p in plans]
        sorts += len(links)
        if arm!='Open':
            for net,chosen in zip(nets,links,strict=True):
                net.reopen(chosen)
        if t==512:
            sorters.clear()
        seconds += process_time()-begin
        size = {len(n.cells) for n in nets}
        assert size=={276 if arm=='Open' else 6}
        stages[str(t)] = dict(before=before,after=core.observe(nets),scores=scores,links=links,
                              pairs=size.pop(),sender_bins=192 if sorters else 0)
    record = dict(trace=trace,stages=stages,end=before,
                  budget=dict(counts=counts,sorts=sorts,peak=276,
                              calls=sum(len(v[0]) for h in trace for v in h)))
    return record,decisions,seconds


def shift(rows):
    return [(x,y[1:]+y[:1]) for x,y in rows]


def changed(record,rows,probe,layout):
    """The new test uses the same fair inputs. The old test remains in the C68 fields."""
    states = dict(record['stages'])
    snapshots = {f'{t}-{k}':states[str(t)][k] for t,k in
                 ((384,'after'),(512,'before'),(512,'after'))}
    snapshots['640'] = record['end']
    frozen = {}
    for key,snapshot in snapshots.items():
        frozen[key] = [[base.answers(x,y[j],leader) for x,y in probe]
                       for j,leader in enumerate(snapshot['leaders'])]
    shifted = layout[1:8]+layout[:1]+layout[8:]
    details = []
    for j,history in enumerate(record['trace']):
        old = {layout[j],layout[(j+1)%8]}
        stale = stale_errors = disagree = errors = 0
        for (ids,votes,*_), (x,y) in zip(history[384:],rows[384:],strict=True):
            exact_old = votes=='0110' and set(base.PAIRS[ids[0]])==old
            conflict = y[j-1]!=y[j]  # After rotation, the preceding receiver has j's old label.
            wrong = int(votes[base.patch(x,ids[0])]=='1')!=y[j]
            if exact_old:
                assert wrong==conflict
                stale += 1
                stale_errors += wrong
            if conflict:
                disagree += 1
                errors += wrong
        details.append(dict(stale=stale,stale_errors=stale_errors,disagree=disagree,errors=errors,
                       access=[core.access(record,j,t,shifted) for t in (384,512)],
                       frozen={k:sum(x[0] for x in v[j]) for k,v in frozen.items()}))
    return dict(receivers=details,frozen={k:base.totals([x for h in v for x in h])
                for k,v in frozen.items()}),[x for h in frozen['640'] for x in h]


def trial(spec):
    seed,task = spec
    hidden = task=='Hidden'
    layout = four.setup(seed)['layout']
    rows = list(source.independent(seed,layout,hidden))
    test = list(prior.generate(seed,layout,'Hidden' if hidden else 'Fair',(False,False)))
    if task=='Changed':
        rows[384:] = shift(rows[384:])
    records, decisions, cpu, reports, outcomes, new = {},{},{},{},{},{}
    for arm in ARMS:
        rec,decisions[arm],cpu[arm] = train(arm,rows)
        records[arm] = rec
        reports[arm],outcomes[arm] = core.evaluate(rec,rows,test,layout,hidden)
        if task=='Changed':
            new[arm],outcomes[arm]['final'] = changed(rec,rows,shift(test),layout)
        for a,b in zip(rec['trace'],records['Support']['trace'],strict=True):
            t = 128 if arm=='Open' else 256
            assert a[:t]==b[:t]
    comparisons = {k:core.compare(outcomes['Support'],outcomes[k]) for k in ARMS[1:]}
    evidence = dict(layout=layout,training=base.encode(rows),test=base.encode(test),
                    records=records,decisions=decisions)
    summary = dict(stats=reports,new=new,comparisons=comparisons)
    print(seed,task,'final errors',*[f"{arm} {v['frozen']['640']['errors']}"
                                     for arm,v in (new or reports).items()],flush=True)
    return f'{seed}-{task}',summary,evidence,cpu


def crossings(rows,arm):
    def difference(key):
        return sum(r['comparisons'][arm][key]['lost']-r['comparisons'][arm][key]['saved'] for r in rows)
    lifetime = sum(r['stats']['Support']['lifetime']['errors']-
                   r['stats'][arm]['lifetime']['errors'] for r in rows)
    return dict(late=difference('late'),strict=difference('strict'),final=difference('final'),life=lifetime)


def decide(scores):
    blocks = {}
    for name,seeds in BLOCKS.items():
        static = [scores[f'{s}-Static'] for s in seeds]
        changed_rows = [scores[f'{s}-Changed'] for s in seeds]
        def lost(arm):
            return sum(a['before'] and not a['immediate'] for row in static for receiver in
                       row['stats'][arm]['receivers'] for a in receiver['access'][1:])
        def solved(arm):
            return sum(r['access'][-1]['end'] for row in changed_rows for r in row['new'][arm]['receivers'])
        static_delta = crossings(static,'Cumulative')
        always = crossings(static,'Always')
        change_delta = crossings(changed_rows,'Cumulative')
        no_regression = all(r['comparisons']['Cumulative'][k]['lost']<=r['comparisons']['Cumulative'][k]['saved']
                            for r in static for k in ('late','final'))
        safe = (max(change_delta['late'],change_delta['final'])<=0 and
                solved('Support')>=max(solved('Cumulative'),4*len(seeds)))
        blocks[name] = dict(static=static_delta,always=always,change=change_delta,safe=safe,
            no_regression=no_regression,threats=lost('Cumulative'),evicted=lost('Support'),
            learned=solved('Support'))
    steady = (all(b['no_regression'] and not b['evicted'] for b in blocks.values())
              and max(blocks['earlier']['static'].values())<0 and max(blocks['fresh']['static'].values())<=0)
    specific = all(max(b['always']['late'],b['always']['final'])<0 for b in blocks.values())
    return dict(blocks=blocks,stationary=steady,fresh_opportunity=blocks['fresh']['threats']>0,
                specific=specific,general=steady and all(b['safe'] for b in blocks.values()))


def compare_sources(root,scores,evidence):
    for key,expected in PINS.items():
        blob = (root/(key+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==expected
        anchor = json.loads(blob)
        for seed in BLOCKS['earlier']:
            for task,old in (('Static','Independent'),('Hidden','Hidden')):
                name = f'{seed}-{task}'
                prior_name = f'{seed}-{old}'
                for arm in ('Cumulative','Open'):
                    if key=='summary':
                        assert scores[name]['stats'][arm]==anchor['cases'][prior_name]['stats'][arm]
                    else:
                        assert evidence[name]['records'][arm]==anchor[prior_name]['records'][arm]
                        assert all(evidence[name][k]==anchor[prior_name][k] for k in ('layout','test','training'))
    for seeds in BLOCKS.values():
        for seed in seeds:
            before,after = (evidence[f'{seed}-{k}'] for k in ('Static','Changed'))
            assert before['training'][:384]==after['training'][:384] and before['test']==after['test']
            for arm in ARMS:
                left,right = before['records'][arm],after['records'][arm]
                for a,b in zip(left['trace'],right['trace'],strict=True):
                    assert a[:385]==b[:385]
                for step in ('128','256','384'):
                    assert left['stages'][step]==right['stages'][step]


def page(scores,cases):
    charts = {}
    for name,item in cases.items():
        methods = {}
        for arm,rec in item['records'].items():
            methods[arm] = dict(links=[s['links'] for t,s in rec['stages'].items() if t!='128'],
                leaders=[s['before']['leaders'] for t,s in rec['stages'].items() if t!='128'],
                frames=[[[ids[0],votes] for ids,votes,*_ in log[256:]] for log in rec['trace']])
        charts[name] = dict(layout=item['layout'],rows=item['training'][256:],decisions=item['decisions'],
                            methods=methods,stats=scores[name]['stats'],new=scores[name]['new'])
    html = Path(__file__).with_suffix('.html.in').read_text()
    return html.replace('__DATA__',base.data(charts)).replace('__PAIRS__',base.data(base.PAIRS))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    specs = [(s,k) for seeds in BLOCKS.values() for s in seeds for k in TASKS]
    scores, cases, cpu = {}, {}, {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for name,score,case,cost in pool.map(trial,specs):
            scores[name],cases[name],cpu[name] = score,case,cost
    compare_sources(args.base,scores,cases)
    summary = dict(cases=scores,decision=decide(scores))
    files = {'summary.json':json.dumps(summary,indent=2,allow_nan=False)+'\n',
             'evidence.json':base.data(cases)+'\n','cpu.json':json.dumps(cpu,indent=2)+'\n',
             'comparison.html':page(scores,cases)}
    args.out.mkdir(parents=True)
    checksums = []
    for name,content in files.items():
        (args.out/name).write_text(content)
        checksums.append(f'{sha256(content.encode()).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(checksums))
    print('Matched C68 controls and change histories',summary['decision'])


if __name__=='__main__':
    main()

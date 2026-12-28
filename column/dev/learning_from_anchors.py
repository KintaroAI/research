"""C83. Bootstrap empty lower cells through frozen readers and a few direct labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import reader_feedback as c81
from reader_feedback import c80,six,base,old,N
from local_readiness import c79

SEEDS = (8301,8302,8303,8304)
HORIZON = 2048
PROBE = 512


def problem(seed,prior):
    rng = Random(f'anchors-{seed}')
    layout = rng.sample(range(24),24)
    initial = [sorted(rng.sample(range(24),4)) for _ in N]
    used = {row[:24] for row in prior['lower']}
    for batch in prior['sources'].values():
        for row in batch:
            used.update((row[:24],row[24:48]))
    data,rows = [],[]
    for _ in range(HORIZON+2*PROBE):
        while True:
            x = [rng.randrange(2) for _ in range(24)]
            word = base.bits(x)
            if word not in used:
                used.add(word)
                break
        extra = [rng.randrange(2) for _ in range(16)]
        y = old.relations([x[k] for k in layout[:8]],1)
        rows.append((x,extra,y,old.relations(y,2)))
        data.append(word+base.bits(extra))
    return layout,initial,data,rows


def graph(top,mapping):
    """An edge knows only the slots read by its learned pair."""
    edges = [[] for _ in N]
    for reader,state in enumerate(top):
        a,b = [mapping.index(p) for p in base.PAIRS[state[0]]]
        edges[a].append((reader,b))
        edges[b].append((reader,a))
    assert all(len(q)==2 for q in edges)
    return edges


def placements(edges,mapping):
    """The experimenter, unlike a cell, sees the entire graph."""
    components = []
    for j in sorted(N,key=mapping.__getitem__):
        if any(j in g for g in components):
            continue
        seen,work = set(),[j]
        while work:
            k = work.pop()
            if k not in seen:
                seen.add(k)
                work.extend(h for _,h in edges[k])
        components.append(sorted(seen,key=mapping.__getitem__))
    assert list(map(len,components))==[4,4]
    plans = {'Direct':list(N)}
    for i in range(2):
        n = str(i+1)
        plans['Split'+n] = [g[i] for g in components]
        plans['Early'+n] = plans['Split'+n]
        plans['Together'+n] = components[i][:2]
    return components,plans


def source(anchor,edges,ready,early):
    if anchor:
        return 'd'
    for reader,neighbor in edges:
        if neighbor in ready:
            return str(reader)
    return str(edges[0][0]) if early else None


def train(anchors,early,initial,top,mapping,scenes):
    assert not six.Cell.live
    six.Cell.created = six.Cell.peak = 0
    begin = process_time()
    edges = graph(top,mapping)
    active,frozen = {},{}
    logs = [dict(start=None,stop=None,trace=[],blocks=[],teachers=[],reports=[]) for j in N]
    messages,outputs = [],[]
    queries = frozen_reads = direct = readiness = sorts = support = 0
    for t,(x,extra,upper_label,label) in enumerate(scenes,1):
        sent,queries_now = [],{}
        frozen_reads += len(frozen)
        for j in N:
            if j in frozen:
                sent.append(c80.forecast(frozen[j],x))
                continue
            teacher = source(j in anchors,edges[j],frozen,early)
            if teacher is None:
                sent.append(0)
                continue
            if j not in active:
                logs[j]['start'] = t-1
                active[j] = c80.Node(initial[j])
            guess,entry = active[j].predict(x)
            logs[j]['trace'].append(entry)
            logs[j]['teachers'].append(teacher)
            sent.append(guess)
            if teacher!='d':
                queries_now[int(teacher)] = None
        upper = c81.predict_upper(top,mapping,sent,extra)
        messages.append(base.bits(sent))
        outputs.append(base.bits(upper))
        # Query selected upper endpoints only. Two users can share a report.
        for k in queries_now:
            queries_now[k] = upper_label(k,upper[k])
        queries += len(queries_now)
        for j,node in active.items():
            teacher = logs[j]['teachers'][-1]
            if teacher=='d':
                correct = label(j,sent[j])
                direct += 1
            else:
                correct = queries_now[int(teacher)]
            logs[j]['reports'].append(int(correct))
            node.feedback(x,correct)
        released = []
        for j,node in active.items():
            updates = len(logs[j]['trace'])
            if updates%128:
                continue
            ready = node.ready()
            readiness += 1
            q = dict(state=node.bank.state(),digest=node.bank.digest(),ready=ready,
                     seen=node.bank.cells[node.bank.lead].seen,revision=None)
            logs[j]['blocks'].append(q)
            if ready:
                logs[j]['stop'] = t
                frozen[j] = q['state']
                released.append(j)
            elif t<HORIZON:
                q['revision'] = node.revise(updates)
                sorts += 1
                support += int(updates>128)
        if active:
            del node
        for j in released:
            del active[j]
    for log in logs:
        log['reports'] = base.bits(log['reports'])
        log['teachers'] = ''.join(log['teachers'])
    calls = sum(len(log['trace']) for log in logs)
    costs = dict(active=calls,checks=2*calls,upper=len(messages)*8,frozen=frozen_reads,
                 direct=direct,queried=queries,deliveries=calls-direct,announced=2*len(frozen),
                 external=direct+queries,senders=24*calls,sorts=sorts,support=support,
                 readiness=readiness,peak=six.Cell.peak,created=six.Cell.created)
    return dict(logs=logs,messages=messages,outputs=outputs,costs=costs),process_time()-begin


def live(rows,anchors):
    for x,extra,low,high in rows[:HORIZON]:
        def direct(j,guess,answers=low):
            assert j in anchors
            return guess==answers[j]
        def upper(j,guess,answers=high):
            return guess==answers[j]
        yield x,extra,upper,direct


def assess(rec,layout,anchors,initial,rows,mapping,top):
    logs = rec['logs']
    final = [c80.snapshot(log,HORIZON,initial[j]) for j,log in enumerate(logs)]
    exact = [c80.exact(q,layout,j,1) for j,q in enumerate(final)]
    cells = []
    for j,log in enumerate(logs):
        teachers = log['teachers']
        counts = {k:teachers.count(k) for k in sorted(set(teachers))}
        cells.append(dict(start=log['start'],stop=log['stop'],teachers=counts,sequence=teachers[::128],
            anchor=j in anchors,paid=len(teachers),exact=exact[j],
            false=bool(log['stop'] and not exact[j]),wrong=0,live=0,idle=0,test=0,
            pair=list(base.PAIRS[final[j][0]]) if teachers else None,table=final[j][1]))
    high_live = late = 0
    errors = []
    for i,(_,_,y,z) in enumerate(rows[:HORIZON]):
        sent = list(map(int,rec['messages'][i]))
        high = list(map(int,rec['outputs'][i]))
        misses = sum(a^b for a,b in zip(z,high,strict=True))
        if not i%128:
            errors.append(0)
        errors[-1] += misses
        high_live += misses
        if i>=HORIZON-512:
            late += misses
        for j,c in enumerate(cells):
            wrong = y[j]^sent[j]
            c['live'] += wrong
            if c['start'] is None or i<c['start']:
                c['idle'] += 1
            elif i<c['start']+c['paid']:
                c['wrong'] += int(logs[j]['reports'][i-c['start']])==wrong
    samples = []
    for lo in (HORIZON,HORIZON+PROBE):
        batch = []
        for x,extra,y,z in rows[lo:lo+PROBE]:
            sent = [c80.forecast(q,x) for q in final]
            if lo==HORIZON:
                for j,c in enumerate(cells):
                    c['test'] += y[j]^sent[j]
            batch.append((old.pack(mapping,sent,extra),z))
        samples.append(batch)
    rec['swaps'],detail = old.intervention(c79.frozen(top),*samples,mapping)
    swaps = {k:sum(d[k] for d in detail) for k in detail[0]}
    high = [sum(int(pred[k])^z[k] for pred,(_,z) in zip(rec['swaps']['normal'],samples[0],strict=True))
            for k in N]
    paths = [exact[j] and exact[(j+2)%8] for j in N]
    return dict(cells=cells,paths=paths,exact=sum(exact),indirect=sum(exact[j] for j in N if j not in anchors),
        wrong=sum(c['wrong'] for c in cells),false=sum(c['false'] for c in cells),
        ready=sum(c['stop'] is not None for c in cells),blocks=errors,
        lower=sum(c['test'] for c in cells),live=high_live,late=late,test=sum(high),high=high,
        swaps=swaps,costs=rec['costs'])


def passes(q):
    m = q['swaps']
    return (q['exact']>=7 and sum(q['paths'])>=6 and max(q['lower'],q['test'])*10<=4096
            and q['late']*5<=4096 and m['conflicts']>=1800
            and m['joint']*5>=4*m['conflicts'] and m['noise_flips']*10<=4096)


def judge(cases):
    def total(name):
        rows = [c['stats'][name] for c in cases.values()]
        values = {k:sum(r[k] for r in rows) for k in ('wrong','false','exact','indirect','test','live','late',
                                                      'lower','ready')}
        values.update({k:sum(r['costs'][k] for r in rows) for k in ('active','direct','external')})
        return values
    reference = all(passes(c['stats']['Direct']) for c in cases.values())
    direct = total('Direct')
    decisions = {}
    for key in ('1','2'):
        split,early,together = [total(a+key) for a in ('Split','Early','Together')]
        learned = True
        for c in cases.values():
            r = c['stats']['Split'+key]
            learned &= (passes(r) and r['indirect']>=5 and not r['false'] and not r['wrong'] and
                        (r['test']-c['stats']['Direct']['test'])*10<=4096)
        success = learned and 2*split['direct']<=direct['direct']
        coverage = split['exact']>together['exact'] and split['test']<together['test']
        waiting = all(split[k]<early[k] for k in ('active','wrong','test'))
        decisions[key] = dict(split=split,early=early,together=together,success=success,coverage=coverage,
                              waiting=waiting,cheaper=split['external']<direct['external'])
    return dict(reference=reference,direct=direct,placements=decisions,
                verdict=('inconclusive' if not reference else
                         'pass' if all(g['success'] for g in decisions.values()) else 'fail'))


def run(seed,prior):
    mapping = prior['mapping']
    past = prior['records']['Ready']
    top = [o['blocks'][-1]['state'] for o in past['logs'][8:]]
    assert all(c80.exact(top[j],mapping,j,2) for j in N)
    components,plans = placements(graph(top,mapping),mapping)
    layout,initial,stream,rows = problem(seed,prior)
    stats,records,times = {},{},{}
    for arm,anchors in plans.items():
        rec,times[arm] = train(anchors,arm.startswith('Early'),initial,top,mapping,live(rows,anchors))
        stats[arm] = assess(rec,layout,anchors,initial,rows,mapping,top)
        records[arm] = rec
        for j in anchors:
            assert rec['logs'][j]==records['Direct']['logs'][j]
    assert sorted(plans['Split1']+plans['Split2'])==sorted(plans['Together1']+plans['Together2'])
    matched = [sum(stats[a+n]['costs']['direct'] for n in ('1','2')) for a in ('Split','Early','Together')]
    assert len(set(matched))==1
    report = dict(base=seed-300,prior=past['costs'],mapping=mapping,top=top,components=components,
                  layout=layout,initial=initial,plans=plans,stats=stats)
    return str(seed),report,dict(stream=stream,records=records),times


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
    archive = c81.anchors(args.base)
    layouts,evidence,cpu = {},{},{}
    with ProcessPoolExecutor(args.jobs) as pool:
        for seed,report,rec,t in pool.map(run,SEEDS,[archive[str(s-300)] for s in SEEDS]):
            layouts[seed],evidence[seed],cpu[seed] = report,rec,t
            print(seed,{a:(q['exact'],q['test']) for a,q in report['stats'].items()},flush=True)
    summary = dict(layouts=layouts,decision=judge(layouts))
    payload = base.data(summary)
    viewer = Path(__file__).with_suffix('.html.in').read_text().replace('@DATA@',payload)
    files = {'summary.json':payload,'evidence.json':base.data(evidence),'resources.json':base.data(cpu),
             'comparison.html':viewer}
    args.out.mkdir(parents=True)
    manifest = []
    for name,value in files.items():
        blob = (value+'\n').encode()
        (args.out/name).write_bytes(blob)
        manifest.append(f'{sha256(blob).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(manifest))
    print('Pinned C80. Decisions',summary['decision'])


if __name__=='__main__':
    main()

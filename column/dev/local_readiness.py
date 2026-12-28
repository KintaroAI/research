"""C80. Release each lower receiver's budget using only local support."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
from time import process_time

import concurrent_messages as c79
from concurrent_messages import old,six,base,N

GROUPS = dict(earlier=(7401,7402,7901,7902),fresh=(8001,8002,8003,8004))
ARMS = ('Ready','Yoked','Staged','Concurrent')
PINS = {'summary':'9374077599e054a9408d452e02844b90029a5a3575cc2e1b91972bef5a8cd122',
        'evidence':'744cf41030f56c9acf45294686ac43124c60d377d67986864cc334cebc7b859c'}


def problem(seed):
    cfg = six.four.setup(seed)
    layout = cfg['layout']
    first = six.c70.examples(seed,layout,'Static')
    source = old.scenes(seed,first)
    rng = Random(f'concurrent-fill-{seed}')
    extras = [[rng.randrange(2) for _ in range(16)] for _ in first]
    data = dict(layout=layout,initial=cfg['fixed'],upper=six.four.setup(f'top-{seed}')['fixed'],
        mapping=Random(f'message-slots-{seed}').sample(range(24),24),
        assignment=Random(f'budget-{seed}').sample(N,8),lower=base.encode(first),
        extras=list(map(base.bits,extras)),sources={k:[base.bits(x+z+n) for x,z,n in batch]
                                                for k,batch in source.items()})
    rows = [(x,h,y,old.relations(y,2)) for (x,y),h in zip(first,extras,strict=True)]
    for x,_,h in source['practice']:
        y = old.relations([x[i] for i in layout[:8]],1)
        rows.append((x,h,y,old.relations(y,2)))
    return data,rows,source


class Node:
    def __init__(self,slots):
        self.bank = six.Bank(slots)
        self.sorter = base.Sorter()

    def predict(self,x):
        return self.bank.predict(x,2)

    def feedback(self,x,correct):
        y = self.bank.feedback(correct)
        self.sorter.observe(x,y,sum(x))

    def ready(self):
        return six.c70.trusted(self.bank.cells[self.bank.lead])

    def revise(self,updates):
        scores = self.sorter.order()
        if updates==128:
            keep = sorted(sorted(range(24),key=scores['Adjusted'].__getitem__,reverse=True)[:4])
            decision = None
        else:
            keep,decision = six.prior.reserve(self.bank,scores['Adjusted'],'Support')
        self.bank.reopen(keep)
        return dict(links=keep,decision=decision,scores=scores,digest=self.bank.digest())


def forecast(state,x):
    return int(state[1][base.patch(x,state[0])]=='1')


def scene(active,stopped,x,noise,mapping,low_y,top_y):
    sent = []
    paid = {}
    for j in N:
        if j in active:
            paid[j] = active[j].predict(x)
            sent.append(paid[j][0])
        else:
            sent.append(forecast(stopped[j],x))
    z = old.pack(mapping,sent,noise)
    for j in N:
        if j+8 in active:
            paid[j+8] = active[j+8].predict(z)
    for idx,(answer,_) in paid.items():
        label = low_y[idx] if idx<8 else top_y[idx-8]
        active[idx].feedback(x if idx<8 else z,answer==label)
    return sent,paid


def train(arm,data,rows,schedule=None):
    assert arm in ARMS and (schedule is not None)==(arm=='Yoked')
    end = 1024 if arm=='Concurrent' else 2048
    assert not six.Cell.live
    six.Cell.peak = six.Cell.created = 0
    start = process_time()
    slots = data['initial']+data['upper']
    active = {j:Node(slots[j]) for j in range(16 if arm=='Concurrent' else 8)}
    logs = [dict(start=0 if j in active else None,trace=[],blocks=[]) for j in range(16)]
    stops = [None]*8
    frozen = {}
    messages = []
    reads = ranks = support = readiness = 0
    for t,(x,noise,y,z) in enumerate(rows[:end],1):
        sent,paid = scene(active,frozen,x,noise,data['mapping'],y,z)
        reads += len(frozen)
        messages.append(base.bits(sent))
        for j,(_,entry) in paid.items():
            logs[j]['trace'].append(entry)
        if t%128:
            continue
        changes = []
        for j in sorted(active):
            node = active[j]
            updates = len(logs[j]['trace'])
            ready = None
            release = False
            if j<8:
                ready = node.ready()
                readiness += 1
                release = ((arm=='Ready' and ready) or (arm=='Yoked' and schedule[j]==t)
                           or (arm=='Staged' and t==1024))
            current = dict(state=node.bank.state(),digest=node.bank.digest(),ready=ready,
                           seen=node.bank.cells[node.bank.lead].seen,revision=None)
            logs[j]['blocks'].append(current)
            if release:
                stops[j] = t
                frozen[j] = current['state'][:2]
                changes.append(j)
            elif t<end:
                current['revision'] = node.revise(updates)
                ranks += 1
                support += int(updates>128)
        del node
        if t<end:
            for j in changes:
                del active[j]
                k = 8+data['assignment'][j]
                assert k not in active
                active[k] = Node(slots[k])
                logs[k]['start'] = t
        assert len(active)==(16 if arm=='Concurrent' else 8)
    seconds = process_time()-start
    count = sum(len(log['trace']) for log in logs)
    assert count==16384 and six.Cell.peak==len(active)*6
    low = sum(len(l['trace']) for l in logs[:8])
    costs = dict(bottom=low,upper=count-low,feedback=count,calls=count*2,frozen=reads,
        senders=count*24,sorts=ranks,support=support,readiness=readiness,
        peak=six.Cell.peak,created=six.Cell.created)
    return dict(logs=logs,stops=stops,messages=messages,costs=costs),seconds


def ready_times(seed):
    # Ready is run exactly once. Supply only its stop times to another layout.
    data,rows,_ = problem(seed)
    return train('Ready',data,rows)


def snapshot(log,t,initial):
    if log['start'] is None or t<=log['start']:
        return [base.INDEX[tuple(initial[:2])],'....',False,0]
    index = min((t-log['start'])//128,len(log['blocks']))-1
    return log['blocks'][index]['state']


def exact(state,order,j,step):
    return state[1]=='0110' and set(base.PAIRS[state[0]])=={order[j],order[(j+step)%8]}


def totals(events):
    if not events:
        return dict(n=0,errors=0,ties=0,refusals=0,constant_errors=0,saved=0,lost=0)
    return base.totals(events)


def inspect(rec,data,rows,source):
    logs = rec['logs']
    end = len(rec['messages'])
    layout,slots = data['layout'],data['mapping']
    live = [[] for _ in range(16)]
    bad,checked,false = [0]*8,[0]*8,[0]*8
    keys = [base.INDEX[c79.path(slots,2,j)] for j in N]
    for i,string in enumerate(rec['messages']):
        x,noise,y,z = rows[i]
        messages = list(map(int,string))
        top = old.pack(slots,messages,noise)
        for j,log in enumerate(logs):
            start = log['start']
            if start is None or i<start or i>=start+len(log['trace']):
                continue
            ids,*state = log['trace'][i-start]
            event = base.answers(x if j<8 else top,y[j] if j<8 else z[j-8],[ids[0],*state])
            live[j].append(event)
            if j>=8:
                h = j-8
                wrong = (messages[h]^messages[(h+2)%8])!=z[h]
                bad[h] += wrong
                if keys[h] in ids:
                    checked[h] += 1
                    false[h] += wrong
    blocks = []
    probes = source['recipient']
    previous = [None]*8
    for t in range(128,end+1,128):
        bottom = [snapshot(logs[j],t,data['initial'][j]) for j in N]
        upper = [snapshot(logs[j+8],t,data['upper'][j]) for j in N]
        low_ok = [exact(bottom[j],layout,j,1) for j in N]
        top_ok = [exact(upper[j],slots,j,2) for j in N]
        paths = [low_ok[j] and low_ok[(j+2)%8] and top_ok[j] for j in N]
        lower_errors = [0]*8
        upper_errors = [0]*8
        for x,_,extra in probes:
            truth = old.relations([x[h] for h in layout[:8]],1)
            target = old.relations(truth,2)
            sent = [forecast(q,x) for q in bottom]
            top = old.pack(slots,sent,extra)
            for j in N:
                lower_errors[j] += sent[j]!=truth[j]
                upper_errors[j] += forecast(upper[j],top)!=target[j]
        for j,s in enumerate(rec['stops']):
            if s and t>=s:
                assert previous[j] is None or previous[j]==lower_errors[j]
                previous[j] = lower_errors[j]
        blocks.append(dict(t=t,lower=lower_errors,upper=upper_errors,bottom=low_ok,top=top_ok,paths=paths))
    recipient,donor = [c79.probes(source[k],layout,slots,bottom) for k in ('recipient','donor')]
    rec['swaps'],detail = old.intervention(c79.frozen(upper),recipient,donor,slots)
    swaps = {k:sum(d[k] for d in detail) for k in detail[0]}
    def stable(n):
        first = next((q['t'] for q in reversed(blocks) if sum(q['paths'])<n),0)+128
        return first if first<=end else 2176
    late = [z for h in live[8:] for z in h[-512:]]
    invalid = [bool(stop and not low_ok[j]) for j,stop in enumerate(rec['stops'])]
    stats = dict(blocks=blocks,six=stable(6),eight=stable(8),swaps=swaps,incorrect=invalid,
                 disagreements=bad,paid=checked,wrong=false,
                 lower=totals([v for h in live[:8] for v in h]),
                 upper=totals([v for h in live[8:] for v in h]),late=totals(late))
    return stats,[h[-512:] for h in live[8:]]


def passes(stats):
    s = stats['swaps']
    q = stats['blocks'][-1]
    return (sum(q['bottom'])>=7 and sum(q['paths'])>=6 and sum(q['upper'])*100<=15*4096 and
            stats['late']['n']==4096 and stats['late']['errors']*5<=4096 and
            s['conflicts']>=1800 and s['joint']*5>=4*s['conflicts'] and s['noise_flips']*10<=4096)


def run(seed,ready,donor):
    data,rows,source = problem(seed)
    records,stats,late,times = {},{},{},{}
    for arm in ARMS:
        rec,times[arm] = ready if arm=='Ready' else train(arm,data,rows,donor if arm=='Yoked' else None)
        records[arm] = rec
        stats[arm],late[arm] = inspect(rec,data,rows,source)
        stats[arm]['pass'] = passes(stats[arm])
    comparisons = {}
    for arm in ('Staged','Yoked'):
        a,b = [],[]
        for h,z in zip(late['Ready'],late[arm],strict=True):
            n = min(len(h),len(z))
            if n:
                a.extend(h[-n:])
                b.extend(z[-n:])
        comparisons[arm] = dict(late=old.overlap(a,b),strict=old.overlap(a,b,True))
    data['records'] = records
    return str(seed),dict(stats=stats,comparisons=comparisons),data,times


def decide(scores,items):
    verdict = {}
    for label,seeds in GROUPS.items():
        def group(arm):
            profiles = [scores[str(n)]['stats'][arm] for n in seeds]
            costs = [items[str(n)]['records'][arm]['costs'] for n in seeds]
            return dict(late=sum(s['late']['errors'] for s in profiles),six=median(s['six'] for s in profiles),
                    test=sum(sum(s['blocks'][-1]['upper']) for s in profiles),
                    low=sum(sum(s['blocks'][-1]['lower']) for s in profiles),
                    false=sum(sum(s['incorrect']) for s in profiles),passed=all(s['pass'] for s in profiles),
                    updates=sum(c['bottom'] for c in costs),reads=sum(c['frozen'] for c in costs))
        r,y,s,c = map(group,ARMS)
        assert (r['updates'],r['reads'])==(y['updates'],y['reads'])
        close = True
        for seed in seeds:
            a,b = (scores[str(seed)]['stats'][arm] for arm in ('Ready','Staged'))
            close &= (a['late']['errors']-b['late']['errors']<=409 and
                      sum(a['blocks'][-1]['upper'])-sum(b['blocks'][-1]['upper'])<=409)
        good = (r['passed'] and s['passed'] and close and not r['false'] and r['low']<=s['low']
                and r['test']<c['test'] and r['late']<c['late'] and r['updates']<s['updates']
                and r['six']+128<=s['six'])
        verdict[label] = dict(groups=dict(zip(ARMS,(r,y,s,c),strict=True)),close=close,good=good,
                              timing=r['test']<y['test'] and r['false']<y['false'])
    return dict(blocks=verdict,recommend=all(u['good'] for u in verdict.values()),
                timing=all(u['timing'] for u in verdict.values()))


def anchors(folder,scores,items):
    for stem,digest in PINS.items():
        blob = (folder/(stem+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==digest
        past = json.loads(blob)
        for seed in map(str,GROUPS['earlier']):
            data = items[seed]
            for arm,key,layers in [('Staged','Staged',('Bottom','Learned')),
                                    ('Concurrent','Concurrent1024',('Lower','Concurrent'))]:
                rec = data['records'][arm]
                if stem=='summary':
                    r = scores[seed]['stats'][arm]
                    ref = past[seed]['endpoints'][key]
                    assert r['swaps']==ref['swaps'] and r['late']==ref['late']
                    assert r['blocks'][-1]['paths']==ref['paths']
                    continue
                assert all(data[k]==past[seed][k] for k in ('mapping','initial','upper','layout','lower','sources','extras'))
                assert rec['swaps']==past[seed]['swaps'][key]
                for j,log in enumerate(rec['logs']):
                    ref = past[seed]['records'][layers[j//8]]
                    assert log['trace']==ref['trace'][j%8][:1024]
                    for i,q in enumerate(log['blocks'],1):
                        stage = ref['stages'].get(str(128*i))
                        snapshot = ref['end'] if stage is None else stage['before']
                        assert q['digest']==snapshot['digests'][j%8]
                        if i<8:
                            assert q['revision']['links']==stage['links'][j%8]


def viewer(scores,items):
    payload = {}
    for seed,item in items.items():
        payload[seed] = dict(assignment=item['assignment'],summary=scores[seed]['stats'],
            stops={a:r['stops'] for a,r in item['records'].items()})
    return Path(__file__).with_suffix('.html.in').read_text().replace('@DATA@',base.data(payload))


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
    keys = [s for group in GROUPS.values() for s in group]
    next_seed = {s:group[(i+1)%4] for group in GROUPS.values() for i,s in enumerate(group)}
    scores,items,times = {},{},{}
    with ProcessPoolExecutor(args.jobs) as pool:
        ready = dict(zip(keys,pool.map(ready_times,keys),strict=True))
        donors = [ready[next_seed[s]][0]['stops'] for s in keys]
        for k,summary,evidence,cpu in pool.map(run,keys,ready.values(),donors):
            scores[k],items[k],times[k] = summary,evidence,cpu
            print(k,[sum(s['blocks'][-1]['upper']) for s in summary['stats'].values()],flush=True)
    anchors(args.base,scores,items)
    results = dict(cases=scores,decision=decide(scores,items))
    files = {'summary.json':base.data(results),'evidence.json':base.data(items),'resources.json':base.data(times),
             'comparison.html':viewer(scores,items)}
    args.out.mkdir(parents=True)
    manifest = []
    for name,value in files.items():
        blob = (value+'\n').encode()
        (args.out/name).write_bytes(blob)
        manifest.append(f'{sha256(blob).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(manifest))
    print('Matched C79, decisions',results['decision'])


if __name__=='__main__':
    main()

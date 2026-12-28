"""C104. Cross practice timing and the sender pair retained for the next opening."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import rule_return as c100
from rule_return import c98,c85,c81,wiring,feedback,base,N,SEEDS,GROUPS,STEPS

CASES = ('Mixed','Fresh','Novel','Return','Stay')
ARMS = ('Recall','CheckA','CheckB','Blind','BlindB')
TRIALS = dict(CheckA='Recall',CheckB='Recall',BlindB='Blind')
PINS = ('71a3f9348f87c44a169a6c94a559058b4202d5f5713c1cb8c199f2af1aca414b',
        'c0e2ef6b3167cee47ede9c3d0a22156988ab5fb794b4ac61bcb5690837c33c61')


def control(folder):
    values = []
    for name,pin in zip(('summary','evidence'),PINS,strict=True):
        raw = (folder/(name+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==pin
        values.append(json.loads(raw))
    return values[0]['layouts'],values[1]


def fresh(seed,rows):
    rng = Random(f'fixed-start-{seed}')
    held = {v[:24] for v in rows[STEPS:]}
    draws = 0
    while True:
        draws += 1
        x = list(map(int,rows[0][:24]))
        walk = []
        for _ in range(STEPS):
            for j in rng.sample(range(24),4):
                x[j] ^= 1
            walk.append(base.bits(x+[rng.randrange(2) for _ in range(16)]))
        if all(v[:24] not in held for v in walk):
            return draws,walk


class Sender(c100.Sender):
    """The one added ID cannot affect a prediction until practice starts."""
    def __init__(self,state,slot,policy):
        super().__init__(state,slot)
        self.policy = policy
        self.key = None

    def observe(self,x,sent,offered,wrong):
        if wrong and self.pending is None and self.slot is not None:
            if self.policy in ('CheckA','Blind'):
                self.key = self.slot[0]
            elif self.policy in ('CheckB','BlindB'):
                self.key = self.held[0]
            else:
                assert self.policy=='Recall'
        arm = 'Blind' if self.policy in ('Blind','BlindB') else 'Recall'
        return self.decide(arm,x,sent,offered,wrong)

    def next_pair(self):
        return self.held[0] if self.key is None else self.key

    def open(self,x,guess):
        # The C100 memory has already copied the departing rule. Only
        # the pair ID goes into the six empty histories of C98 practice.
        links = list(base.PAIRS[self.next_pair()])
        links += [j for j in range(24) if j not in links][:2]
        self.node = c98.c95.Node(sorted(links),x)
        self.sign = 1-guess
        self.held = self.key = None
        self.age = 0


# Preserve C100's order of forecasts, replies, updates and cost accounting.
def train(policies,start,slots,top,mapping,stream):
    """The learner receives a current-scene correctness callback and no lower labels."""
    assert not c85.Resident.live
    c85.Resident.peak = 0
    clock = process_time()
    readers = wiring(top,mapping)
    cells = [Sender(q,slot,p) for q,slot,p in zip(start,slots,policies,strict=True)]
    logs = [[] for _ in N]
    events = [[] for _ in N]
    rec = dict(logs=logs,events=events,sent=[],upper=[],reports=[],origins=[[] for _ in N])
    previous = None
    active = checking = accepted = updates = created = queries = 0
    memory = []
    for t,(x,noise,errors,direct) in enumerate(stream,1):
        assert direct is None
        sent = [q.predict(x,logs[j]) for j,q in enumerate(cells)]
        offered = [q.offer(x) for q in cells]
        upper = c81.predict_upper(top,mapping,sent,noise)
        failed = errors(upper)
        rec['sent'].append(base.bits(sent))
        rec['upper'].append(base.bits(upper))
        rec['reports'].append(base.bits([1-v for v in failed]))
        truths = [g^f for g,f in zip(upper,failed,strict=True)]
        sample = t%128==0
        for j,q in enumerate(cells):
            if q.node is not None:
                a,b = readers[j][:2]
                last = logs[j][-1]
                active += 1
                updates += 2*q.update(x,truths[a]^previous[a],truths[b]^previous[b],last)
                if q.node is None:
                    last.update(stop=t,state=q.state())
                    sample = True
                continue
            wrong,demand = feedback(readers[j],failed)
            queries += demand
            if offered[j] is not None:
                checking += 1
                accepted += wrong is not None
                evidence = None if wrong is None else sent[j]^wrong
                events[j][-1]['checks'].append([offered[j],evidence])
            elif wrong:
                events[j].append(dict(wake=t,slot=q.slot,checks=[],decision=None,restore=None))
            origin = q.next_pair()
            action = q.observe(x,sent[j],offered[j],wrong)
            if action:
                sample = True
            if action in ('learn','restore'):
                events[j][-1].update(decision=t,restore=action=='restore')
                if action=='learn':
                    rec['origins'][j].append(origin)
                    links = sorted({i for k in q.node.bank.cells for i in base.PAIRS[k]})
                    logs[j].append(dict(wake=t,initial=links,anchor=q.sign,trace=[],blocks=[],stop=None,state=None))
                    created += 6
        previous = truths
        assert c85.Resident.live==6*sum(q.node is not None for q in cells)
        if sample:
            memory.append([t,c85.footprint((cells,previous,readers,top,mapping))])
    elapsed = process_time()-clock
    assert t==STEPS
    rec['end'] = [q.state() for q in cells]
    rec['reserved'] = [q.key for q in cells]
    rec['slots'] = [q.slot for q in cells]
    blocks = [b for h in logs for lesson in h for b in lesson['blocks']]
    for h in logs:
        for lesson in h:
            current = set(lesson['initial'])
            for b in lesson['blocks']:
                if b['revision']:
                    new = set(b['revision']['links'])
                    count = len(new&current)
                    created += 6-count*(count-1)//2
                    current = new
    rec['costs'] = dict(active=active,checking=checking,accepted=accepted,lower=2*(active+checking),
        updates=updates,frozen=8*t-active-checking,upper=8*t,scores=24*active,functions=updates*5,
        previous=updates,readiness=len(blocks),fits=sum(b['candidate']['present'] for b in blocks),
        sorts=sum(bool(b['revision']) for b in blocks),assigned=sum(b['next'] is not None for b in blocks),
        created=created,peak=c85.Resident.peak,reports=8*t,returns=16*t,changes=2*active,
        queries=queries,relay=4*queries,hops=8*queries)
    return rec,dict(seconds=elapsed,bytes=memory)


def rules(case,slots):
    for arm in ARMS:
        yield arm,[arm]*8
    if case=='Novel':
        for j,slot in enumerate(slots):
            if slot is not None:
                for key,base_arm in TRIALS.items():
                    yield f'{key}@{j}',[key if i==j else base_arm for i in N]


def same_prefix(a,b,t):
    for key in ('sent','upper','reports'):
        assert a[key][:t]==b[key][:t]


def matched(a,b,j):
    """Both interventions start on the same local evidence."""
    p,q = a['logs'][j][0],b['logs'][j][0]
    t = p['wake']
    assert (t,p['anchor'])==(q['wake'],q['anchor'])
    assert a['events'][j][0]==b['events'][j][0]
    same_prefix(a,b,t)
    if p['initial']==q['initial']:
        for key in ('sent','upper','reports'):
            assert a[key]==b[key]


def audit_paths(case,task,arms):
    if case in ('Return','Stay'):
        for arm in ARMS:
            assert not any(arms[arm]['logs'])
            same_prefix(arms[arm],arms['Recall'],STEPS)
        return
    if case=='Novel':
        for j in task['novel']:
            for arm,ref in TRIALS.items():
                matched(arms[f'{arm}@{j}'],arms[ref],j)
        return
    j, = task['novel']
    k, = task['returning']
    first = arms['Recall']['events'][j][0]
    for name in ARMS:
        a = arms[name]
        assert a['events'][k][0]['restore'] and not a['logs'][k]
        same_prefix(a,arms['Recall'],first['decision'])
        for key in ('wake','checks','decision','slot'):
            assert a['events'][j][0][key]==first[key]
    matched(arms['CheckB'],arms['CheckA'],j)
    matched(arms['BlindB'],arms['Blind'],j)
    for key,ref in [('CheckA','Blind'),('CheckB','BlindB')]:
        p,q = arms[key]['logs'][j][0],arms[ref]['logs'][j][0]
        assert p['initial']==q['initial']
        if first['restore']:
            same_prefix(arms[key],arms[ref],STEPS)
        else:
            assert p['wake']==first['decision']<q['wake']
    same_prefix(arms['Recall'],arms['CheckA' if first['restore'] else 'CheckB'],STEPS)


def stages(rec,j,first):
    h = rec['logs'][j][0]
    start = h['wake']
    stop = h['stop'] or STEPS
    assert stop-start>=128
    def errors(left,right):
        return sum(int(v[j]=='0')+int(v[j-2]=='0') for v in rec['reports'][left:right])
    return dict(origin=list(base.PAIRS[rec['origins'][j][0]]),initial=h['initial'],anchor=h['anchor'],
                opened=start,stop=h['stop'],before=errors(first-1,start),early=errors(start,start+128),
                rest=errors(start+128,stop),after=errors(stop,STEPS))


def run(seed,old,saved):
    draws,walk = fresh(seed,saved['rows'])
    spec = dict(old,metrics={},draws=draws,cases=dict(old['cases'],Fresh=old['cases']['Mixed']))
    records = dict(fresh=walk,cases={})
    resources = {}
    for case in CASES:
        task = spec['cases'][case]
        lines = walk+saved['rows'][STEPS:] if case=='Fresh' else saved['rows']
        rows = [(list(map(int,v[:24])),list(map(int,v[24:]))) for v in lines]
        batch = list(c98.episode(rows,c100.stationary(spec),task))
        arms = records['cases'][case] = {}
        metrics = spec['metrics'][case] = {}
        resources[case] = {}
        for name,policies in rules(case,spec['slots']):
            rec,cpu = train(policies,spec['start'],spec['slots'],spec['top'],spec['mapping'],c81.live(batch,False))
            observed = c100.score(rec,spec,task,batch)
            if case!='Fresh' and name in ('Recall','Blind'):
                control = {k:v for k,v in rec.items() if k not in ('origins','reserved')}
                assert control==saved['cases'][case][name] and observed==old['metrics'][case][name]
            for j in task['novel']:
                observed['cells'][j]['phase'] = stages(rec,j,spec['switch'])
            arms[name],metrics[name],resources[case][name] = rec,observed,cpu
        audit_paths(case,task,arms)
    return str(seed),spec,records,resources


def judge(layouts):
    panels = []
    result = {}
    for case in ('Mixed','Fresh'):
        result[case] = {}
        for group,ids in GROUPS.items():
            selected = []
            total = 0
            for seed in ids:
                item = layouts[str(seed)]
                m = item['metrics'][case]
                j, = item['cases'][case]['novel']
                total += m['Recall']['cells'][j]['live']-m['Blind']['cells'][j]['live']
                if not m['Recall']['cells'][j]['events'][0]['restore']:
                    selected.append((m,j))
            def counts(arm):
                errors = late = test = outside = 0
                for m,j in selected:
                    q = m[arm]
                    c = q['cells'][j]
                    errors += c['live']
                    late += c['late']
                    test += c['test']
                    outside += q['outside']+q['test']['collateral']
                return [errors,late,test,outside]
            raw = {a:counts(a) for a in ARMS}
            contrast = {}
            for k,x,y in [('early','CheckB','CheckA'),('late','BlindB','Blind'),
                          ('atA','CheckA','Blind'),('atB','CheckB','BlindB')]:
                contrast[k] = [u-v for u,v in zip(raw[x],raw[y],strict=True)]
            assert raw['Recall']==raw['CheckB']
            assert total==contrast['early'][0]+contrast['atA'][0]==contrast['late'][0]+contrast['atB'][0]
            result[case][group] = dict(n=len(selected),gap=total,contrasts=contrast)
            panels.append(result[case][group])
    def explains(dim):
        return all(row['n'] and row['gap']>0 and
                   all(2*row['contrasts'][k][0]>row['gap'] for k in dim) for row in panels[:2])
    def favor(dim,sign):
        return all(row['n'] and all(sign*row['contrasts'][k][0]>0 and
            all(sign*v>=0 for v in row['contrasts'][k][1:]) for k in dim) for row in panels)
    pair,time = ('early','late'),('atA','atB')
    result['dominant'] = 'inputs' if explains(pair) else 'timing' if explains(time) else 'mixed'
    result['inputs'] = 'A' if favor(pair,1) else 'B' if favor(pair,-1) else 'neither'
    result['timing'] = 'blind' if favor(time,1) else 'checked' if favor(time,-1) else 'neither'
    return result


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('control','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    old,saved = control(args.control)
    layouts,evidence,cpu = {},{},{}
    with ProcessPoolExecutor(args.jobs) as pool:
        runs = pool.map(run,SEEDS,[old[str(s)] for s in SEEDS],[saved[str(s)] for s in SEEDS])
        for seed,report,rec,t in runs:
            layouts[seed],evidence[seed],cpu[seed] = report,rec,t
            print(seed,'matched C100, verified openings',flush=True)
    summary = dict(layouts=layouts,decision=judge(layouts))
    payload = base.data(summary)
    traces = {s:{k:{a:''.join(r['reports']) for a,r in arms.items()}
                 for k,arms in item['cases'].items()} for s,item in evidence.items()}
    template = Path(__file__).with_suffix('.html.in').read_text()
    viewer = template.replace('@DATA@',payload).replace('@REPORTS@',base.data(traces))
    files = {'summary.json':payload,'evidence.json':base.data(evidence),'resources.json':base.data(cpu),
             'comparison.html':viewer}
    args.out.mkdir(parents=True)
    manifest = []
    for name,value in files.items():
        blob = (value+'\n').encode()
        (args.out/name).write_bytes(blob)
        manifest.append(f'{sha256(blob).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(manifest))
    for k,row in summary['decision'].items():
        print(k,row)


if __name__=='__main__':
    main()

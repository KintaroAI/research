"""C98. Reopen a local learner on a pattern of upper errors, with no new lower labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import second_check as c95
from second_check import c92,c87,c85,c81,c80,base,N
from ambiguous_feedback import wiring

CASES = ('Stable','Single','Across','Opposite')
ARMS = ('Frozen','Readers','Relay')
GROUPS = dict(earlier=c95.GROUPS['replay'],later=c95.GROUPS['fresh'])
SEEDS = c95.SEEDS
STEPS,TEST = 1280,512
PINS = dict(summary='92dadeb94675b43ed0d8814c1a26849504ddfb1926b2ad94ed1a2a8263c4e865',
            evidence='e8456efc2d4bef29f72cfd4ed2a27bdd6005d2d416f367a3e09169a8faf9cae4')


def load(folder):
    records = {}
    for key,pin in PINS.items():
        b = (folder/(key+'.json')).read_bytes()
        assert sha256(b).hexdigest()==pin
        records[key] = json.loads(b)
    return records['summary']['layouts'],records['evidence']


def bit00(state):
    return int(state[1][0]=='1')^state[2]


def targets(layout,signs,picks,substitutes,sides,new_signs):
    pairs = []
    for j in N:
        p = [layout[j],layout[(j+1)%8]]
        if j in picks:
            i = picks.index(j)
            p[sides[i]] = substitutes[i]
            signs[j] = new_signs[i]
        pairs.append(sorted(p))
    return pairs,signs


def problem(seed,prior,old,archive):
    mapping,top = old['mapping'],old['top']
    assert mapping==prior['mapping'] and top==[v['blocks'][-1]['state'] for v in prior['records']['Ready']['logs'][8:]]
    assert all(c80.exact(top[j],mapping,j,2) for j in N)
    locked = archive['walks']['4']['records']['Target']
    lower = []
    for j in N:
        q = locked['logs'][j]['blocks'][-1]['state']
        b = old['stats']['4']['Target']['cells'][j]
        assert b['stop']==locked['stops'][j] and b['stop'] and b['blocks'][-1]['exact']
        assert q[:2]==[base.INDEX[tuple(b['target'])],b['goal']]
        lower.append([*q[:2],locked['rounds'][-1][j][1]])
    gauge = [bit00(lower[j])^old['signs'][j] for j in N]
    assert all(gauge[j]==gauge[(j+2)%8] for j in N)
    order = old['layout']
    draw = Random(f'reopen-{seed}')
    switch = 1+draw.randint(1,128)
    j = draw.randrange(8)
    substitutes = draw.sample(order[8:],2)
    sides = [draw.randrange(2) for _ in range(2)]
    new_signs = [draw.randrange(2) for _ in range(2)]
    def scenario(picks):
        pairs,signs = targets(order,old['signs'].copy(),picks,substitutes,sides,new_signs)
        return dict(changed=picks,pairs=pairs,signs=signs,
                    affected=sorted(set(picks)|{(h-2)%8 for h in picks}))
    tasks = dict(Stable=scenario([]),Single=scenario([j]),Across=scenario([j,(j+3)%8]),
                 Opposite=scenario([j,(j+4)%8]))
    spec = dict(switch=switch,start=lower,top=top,mapping=mapping,base=old['base'],gauge=gauge,
                cases=tasks,prior=old['stats']['4']['Target']['costs'])
    used = {v[:24] for v in prior['lower']}
    for scenes in prior['sources'].values():
        for v in scenes:
            used.update((v[:24],v[24:48]))
    for batch in (archive['stream'],archive['probes'],*(z['rows'] for z in archive['walks'].values())):
        used.update(v[:24] for v in batch)
    x = [int(v) for v in archive['walks']['4']['rows'][-1][:24]]
    rows = []
    for t in range(STEPS+TEST):
        if t<STEPS:
            x = x.copy()
            for p in draw.sample(range(24),4):
                x[p] ^= 1
        else:
            while True:
                x = [draw.randrange(2) for _ in range(24)]
                if base.bits(x) not in used:
                    break
        used.add(base.bits(x))
        rows.append((x,[draw.randrange(2) for _ in range(16)]))
    return spec,rows


def episode(rows,spec,task):
    for n,(x,noise) in enumerate(rows,1):
        now = spec['cases']['Stable'] if n<spec['switch'] else task
        y = [x[a]^x[b]^q for (a,b),q in zip(now['pairs'],now['signs'],strict=True)]
        yield x,noise,y,c81.old.relations(y,2)


def alarm(arm,wire,miss):
    if arm=='Frozen':
        return False
    a,b = wire[:2]
    if not (miss[a] and miss[b]):
        return False
    return arm=='Readers' or not (miss[wire[2]] or miss[wire[3]])


def emit(state,x):
    return c80.forecast(state,x)^state[2]


class Cell:
    """Keep a sign and either the deployed table or the six active histories."""
    def __init__(self,state):
        self.held,self.sign = state[:2],state[2]
        self.node = None
        self.age = 0

    def predict(self,x,log):
        if self.node is None:
            return c80.forecast(self.held,x)^self.sign
        guess,trace = self.node.predict(x)
        log[-1]['trace'].append([trace,self.node.bank.ordinary])
        return guess^self.sign

    def open(self,x,guess):
        assert self.node is None
        links = list(base.PAIRS[self.held[0]])
        links = sorted(links+[i for i in range(24) if i not in links][:2])
        self.sign = 1-guess
        self.node = c95.Node(links,x)
        self.held = None
        self.age = 0
        return links

    def update(self,x,u,v,record):
        """Only the two reports of change since the preceding scene arrive here."""
        use = int(u==v)
        record['trace'][-1].extend((u&v,use))
        c87.learn(self.node,x,u&v,use)
        self.age += 1
        if self.age%128==0:
            node = self.node
            bank = node.bank
            ranked = c92.candidate(node)
            block = dict(state=bank.state(),digest=bank.digest(),candidate=ranked,revision=None,next=None)
            record['blocks'].append(block)
            if ranked['ready']:
                self.held = ranked['state'][:2]
                self.node = None
            else:
                block['revision'] = node.revise(self.age)
                block['next'] = bank.assign('Target',ranked,None)
        return use

    def state(self):
        pair,table = self.held if self.node is None else self.node.bank.state()[:2]
        return [pair,table,self.sign]


def train(arm,start,top,mapping,stream):
    """The stream supplies only raw data, distractors and a correctness callback."""
    assert not c85.Resident.live
    c85.Resident.peak = 0
    clock = process_time()
    readers = wiring(top,mapping) if arm=='Relay' else c81.routes(top,mapping) if arm=='Readers' else None
    cells = [Cell(state) for state in start]
    logs = [[] for _ in N]
    rec = dict(logs=logs,sent=[],upper=[],reports=[])
    previous = None
    active = updates = created = 0
    memory = []
    for t,(x,extra,errors,direct) in enumerate(stream,1):
        assert direct is None
        sent = [q.predict(x,logs[j]) for j,q in enumerate(cells)]
        upper = c81.predict_upper(top,mapping,sent,extra)
        failed = errors(upper)
        rec['sent'].append(base.bits(sent))
        rec['upper'].append(base.bits(upper))
        rec['reports'].append(base.bits([1-v for v in failed]))
        if arm!='Frozen':
            truths = [g^f for g,f in zip(upper,failed,strict=True)]
            for j,q in enumerate(cells):
                if q.node is not None:
                    a,b = readers[j][:2]
                    last = logs[j][-1]
                    active += 1
                    updates += 2*q.update(x,truths[a]^previous[a],truths[b]^previous[b],last)
                    if q.node is None:
                        last.update(stop=t,state=q.state())
                elif alarm(arm,readers[j],failed):
                    links = q.open(x,sent[j])
                    logs[j].append(dict(wake=t,initial=links,anchor=q.sign,trace=[],blocks=[],stop=None,state=None))
                    created += 6
            previous = truths
        assert c85.Resident.live==6*sum(q.node is not None for q in cells)
        if t%128==0 or (arm!='Frozen' and any(h and h[-1]['wake']==t for h in logs)):
            memory.append([t,c85.footprint((cells,previous,readers,top,mapping))])
    elapsed = process_time()-clock
    assert t==STEPS
    rec['end'] = [c.state() for c in cells]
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
    rec['costs'] = dict(active=active,lower=2*active,updates=updates,frozen=8*t-active,upper=8*t,
        scores=24*active,functions=updates*5,previous=updates,readiness=len(blocks),
        fits=sum(b['candidate']['present'] for b in blocks),sorts=sum(bool(b['revision']) for b in blocks),
        assigned=sum(b['next'] is not None for b in blocks),created=created,peak=c85.Resident.peak,
        reports=8*t,returns=16*t*int(arm!='Frozen'),relay=16*t*int(arm=='Relay'),changes=2*active)
    return rec,dict(seconds=elapsed,bytes=memory)


def status(state,j,task,gauge):
    if tuple(task['pairs'][j])!=base.PAIRS[state[0]] or state[1] not in ('0110','1001'):
        return -1
    return bit00(state)^task['signs'][j]^gauge[j]


def carry(start,current):
    return [[q[0],q[1],bit00(before)^int(q[1][0]=='1')] for before,q in zip(start,current,strict=True)]


def probes(states,spec,task,tests,rec):
    affected = task['affected']
    gauge = spec['gauge']
    aligned = [status(q,j,task,gauge) for j,q in enumerate(states)]
    exact = sum(max(aligned[i::2].count(0),aligned[i::2].count(1)) for i in (0,1))
    paths = [aligned[j]>=0 and aligned[j]==aligned[(j+2)%8] for j in N]
    upper = [0]*8
    lower = [0]*8
    literal = [0]*8
    output = []
    for x,noise,y,z in tests:
        sent = [emit(q,x) for q in states]
        high = c81.predict_upper(spec['top'],spec['mapping'],sent,noise)
        output.append(base.bits(sent+high))
        for j in N:
            upper[j] += high[j]^z[j]
            literal[j] += sent[j]^y[j]
            lower[j] += sent[j]^y[j]^gauge[j]
    rec.extend(output)
    test = sum(upper[j] for j in affected)
    adjusted = sum(min(sum(lower[i::2]),2048-sum(lower[i::2])) for i in (0,1))
    signs = dict(same=0,flipped=0)
    for j in task['changed']:
        name = 'flipped' if task['signs'][j]!=spec['cases']['Stable']['signs'][j] else 'same'
        signs[name] += upper[j]+upper[j-2]
    assert sum(signs.values())==test
    return dict(upper=upper,lower=lower,literal=sum(literal),adjusted=adjusted,status=aligned,
                exact=exact,paths=sum(paths),test=test,collateral=sum(upper)-test,signs=signs)


def score(rec,spec,task,practice,tests):
    first = spec['switch']
    changed = task['changed']
    affected = task['affected']
    before = live = late = outside = 0
    blocks = [0]*10
    for t,line in enumerate(rec['reports'],1):
        blocks[(t-1)//128] += line.count('0')
        if t<first:
            before += line.count('0')
        else:
            mistakes = sum(line[i]=='0' for i in affected)
            live += mistakes
            outside += line.count('0')-mistakes
            if t>STEPS-256:
                late += mistakes
    rec['probe'] = []
    test = probes(rec['end'],spec,task,tests,rec['probe'])
    diagnostics = []
    for j,log in enumerate(rec['logs']):
        events = []
        for event in log:
            t = event['wake']
            target = practice[t-1][2][j]^spec['gauge'][j]
            result = status(event['state'],j,task,spec['gauge']) if event['stop'] is not None else None
            events.append(dict(wake=t,stop=event['stop'],attempts=len(event['trace']),
                anchor_error=event['anchor']!=target,false=t<first or j not in changed,result=result))
        end = rec['end'][j]
        diagnostics.append(dict(events=events,trained=bool(log and log[-1]['stop']),untouched=end==spec['start'][j],
             pair=list(base.PAIRS[end[0]]),identity=list(base.PAIRS[end[0]])==task['pairs'][j],
             correct=test['status'][j]==0))
    return dict(cells=diagnostics,test=test,blocks=blocks,costs=rec['costs'],before=before,
                live=live,late=late,outside=outside)


def judge(layouts):
    result = {}
    for group,ids in GROUPS.items():
        batch = [layouts[str(seed)] for seed in ids]
        stable = all(not any(m['blocks']) and not m['costs']['active'] and
                     all(not c['events'] and c['untouched'] for c in m['cells']) and m['test']['exact']==8
                     for row in batch for m in row['metrics']['Stable'].values())
        gates = {}
        for key in CASES[1:]:
            changed = recovered = false = detected = pre = harmed = collateral = 0
            live = late = test = frozen = reader_false = reader_work = work = 0
            reader_live = reader_test = same = flipped = 0
            for row in batch:
                task = row['cases'][key]
                m = row['metrics'][key]
                relay,reader = m['Relay'],m['Readers']
                changed += len(task['changed'])
                for j,c in enumerate(relay['cells']):
                    if j in task['changed']:
                        detected += any(not q['false'] for q in c['events'])
                        recovered += c['trained'] and c['correct']
                    else:
                        harmed += not c['untouched']
                    false += sum(v['false'] for v in c['events'])
                    reader_false += sum(v['false'] for v in reader['cells'][j]['events'])
                collateral += relay['outside']+relay['test']['collateral']
                pre += relay['before']
                live += relay['live']
                frozen += m['Frozen']['live']
                test += relay['test']['test']
                late += relay['late']
                work += relay['costs']['active']
                reader_work += reader['costs']['active']
                reader_live += reader['live']
                reader_test += reader['test']['test']
                same += relay['carry']['signs']['same']-relay['test']['signs']['same']
                flipped += relay['carry']['signs']['flipped']-relay['test']['signs']['flipped']
            good = (stable and detected==changed and not (false or pre or harmed or collateral)
                and 10*recovered>=9*changed and 20*test<=2*changed*TEST and 20*late<=2*changed*256
                and frozen>0 and live*2<=frozen)
            cheaper = false<reader_false and work<reader_work and live<=reader_live and test<=reader_test
            gates[key] = dict(recovery=good,exchange=cheaper,sign=flipped>0 and same>=0)
        result[group] = dict(stable=stable,gates=gates)
    return result


def run(seed,prior,old,archive):
    spec,rows = problem(seed,prior,old,archive)
    records = dict(rows=[base.bits(x+extra) for x,extra in rows],cases={})
    spec['metrics'] = {}
    times = {}
    for key,task in spec['cases'].items():
        data = list(episode(rows,spec,task))
        tests = data[STEPS:]
        spec['metrics'][key] = {}
        records['cases'][key] = {}
        times[key] = {}
        for arm in ARMS:
            record,timing = train(arm,spec['start'],spec['top'],spec['mapping'],c81.live(data,False))
            times[key][arm] = timing
            metrics = score(record,spec,task,data[:STEPS],tests)
            if arm=='Relay':
                record['carry'] = []
                metrics['carry'] = probes(carry(spec['start'],record['end']),spec,task,tests,record['carry'])
            records['cases'][key][arm] = record
            spec['metrics'][key][arm] = metrics
            if key=='Stable':
                assert not any(metrics['blocks']) and not any(record['logs']) and record['end']==spec['start']
    return str(seed),spec,records,times


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base','prior','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    archive = c81.anchors(args.base)
    prior,history = load(args.prior)
    layouts,evidence,cpu = {},{},{}
    with ProcessPoolExecutor(args.jobs) as pool:
        runs = pool.map(run,SEEDS,[archive[str(c95.parent(s))] for s in SEEDS],
                        [prior[str(s)] for s in SEEDS],[history[str(s)] for s in SEEDS])
        for seed,report,rec,t in runs:
            layouts[seed],evidence[seed],cpu[seed] = report,rec,t
            print(seed,{k:[(q[a]['costs']['active'],q[a]['test']['test']) for a in ARMS]
                        for k,q in report['metrics'].items()},flush=True)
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

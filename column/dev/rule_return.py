"""C100. Can a local learner recognize a rule it used before a silent change?"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import reopen_practice as c98
from reopen_practice import c95,c85,c81,wiring,base,N,STEPS,TEST,SEEDS,GROUPS

CASES = ('Stay','Return','Novel','Mixed')
ARMS = ('Relearn','Probe','Blind','Recall')
PINS = dict(summary='21ea9654cc3b85e08dfbf6c4907378ace3183ca0ed06d03264d707b6f69ae5e7',
            evidence='7be14cfac695978ac8355e73eec83255cb9d228c5983513fa342b56ab42018fc')


def pinned(folder):
    records = {}
    for key,pin in PINS.items():
        body = (folder/(key+'.json')).read_bytes()
        assert sha256(body).hexdigest()==pin
        records[key] = json.loads(body)
    return records['summary']['layouts'],records['evidence']


def feedback(wire,miss):
    """Demand two replies only when both readers fail. None means abstain."""
    a,b,c,d = wire
    if miss[a]!=miss[b]:
        return None,0
    if not miss[a]:
        return False,0
    left,right = miss[c],miss[d]
    return (None if left or right else True),1


class Sender(c98.Cell):
    """Keep a single saved function and two local counters during checks."""
    def __init__(self,state,slot):
        super().__init__(state)
        self.slot = slot
        self.pending = None

    def offer(self,x):
        return c98.emit(self.slot,x) if self.pending is not None else None

    def decide(self,arm,x,sent,offered,wrong):
        """A confirmed fault outside verification opens a new decision."""
        if self.pending is None:
            if not wrong:
                return None
            if self.slot is not None:
                self.pending = [0,0]
                return 'check'
        else:
            if wrong is None:
                return None
            self.pending[0] += 1
            self.pending[1] += offered==(sent^wrong)
            if self.pending[0]<4:
                return None
            matched = self.pending[1]
            self.pending = None
            if arm=='Blind' or (arm=='Recall' and matched==4):
                self.held,self.sign = self.slot[:2],self.slot[2]
                self.slot = None
                return 'restore'
        if arm!='Relearn':
            self.slot = self.state()
        self.open(x,1-(sent^wrong))
        return 'learn'


def train(arm,start,slots,top,mapping,stream):
    """The learner receives a current-scene correctness callback and no lower labels."""
    assert not c85.Resident.live
    c85.Resident.peak = 0
    clock = process_time()
    readers = wiring(top,mapping)
    cells = [Sender(q,None if arm=='Relearn' else slot) for q,slot in zip(start,slots,strict=True)]
    logs = [[] for _ in N]
    events = [[] for _ in N]
    rec = dict(logs=logs,events=events,sent=[],upper=[],reports=[])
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
            action = q.decide(arm,x,sent[j],offered[j],wrong)
            if action:
                sample = True
            if action in ('learn','restore'):
                events[j][-1].update(decision=t,restore=action=='restore')
                if action=='learn':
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


def replay(old,saved):
    """Acquire the slot during an exact replay of the first change."""
    rows = [(list(map(int,v[:24])),list(map(int,v[24:]))) for v in saved['rows']]
    task = old['cases']['Opposite']
    stream = c81.live(list(c98.episode(rows,old,task)),False)
    rec,timing = train('Recall',old['start'],[None]*8,old['top'],old['mapping'],stream)
    control = saved['cases']['Opposite']['Relay']
    for key in ('logs','sent','upper','reports','end'):
        assert rec[key]==control[key]
    assert all(rec['costs'][k]==v for k,v in control['costs'].items() if k!='relay')
    for j in N:
        assert c98.status(rec['end'][j],j,task,old['gauge'])==0
        assert not rec['logs'][j] or rec['logs'][j][-1]['stop']
        assert rec['slots'][j]==(old['start'][j] if j in task['changed'] else None)
    return rec,timing


def problem(seed,prior,archive,old,saved,start):
    rng = Random(f'return-{seed}')
    switch = 1+rng.randint(1,128)
    a,b = old['cases']['Stable'],old['cases']['Opposite']
    changed = b['changed']
    occupied = {i for p in a['pairs']+b['pairs'] for i in p}
    new = rng.sample([i for i in range(24) if i not in occupied],2)
    pairs = b['pairs'].copy()
    signs = b['signs'].copy()
    for j,u in zip(changed,new,strict=True):
        common, = set(a['pairs'][j]) & set(b['pairs'][j])
        pairs[j] = sorted([common,u])
        signs[j] = rng.randrange(2)
    def case(returning,novel):
        picks = returning+novel
        return dict(changed=picks,returning=returning,novel=novel,affected=sorted(picks+[(j-2)%8 for j in picks]),
            pairs=[a['pairs'][j] if j in returning else pairs[j] if j in novel else b['pairs'][j] for j in N],
            signs=[a['signs'][j] if j in returning else signs[j] if j in novel else b['signs'][j] for j in N])
    cases = dict(Stay=case([],[]),Return=case(changed,[]),Novel=case([],changed),Mixed=case(changed[:1],changed[1:]))
    spec = dict(switch=switch,base=old['base'],top=old['top'],mapping=old['mapping'],gauge=old['gauge'],
                start=start['end'],slots=start['slots'],cases=cases,replay=start['costs'])
    used = {v[:24] for v in prior['lower']}
    for scenes in prior['sources'].values():
        for v in scenes:
            used.update((v[:24],v[24:48]))
    for batch in (archive['stream'],archive['probes'],*(z['rows'] for z in archive['walks'].values()),saved['rows']):
        used.update(v[:24] for v in batch)
    x = [int(v) for v in saved['rows'][STEPS-1][:24]]
    rows = []
    for t in range(STEPS+TEST):
        if t<STEPS:
            x = x.copy()
            for p in rng.sample(range(24),4):
                x[p] ^= 1
        else:
            while True:
                x = [rng.randrange(2) for _ in range(24)]
                if base.bits(x) not in used:
                    break
        used.add(base.bits(x))
        rows.append((x,[rng.randrange(2) for _ in range(16)]))
    return spec,rows


def stationary(spec):
    return dict(spec,cases=dict(spec['cases'],Stable=spec['cases']['Stay']))


def score(rec,spec,task,batch):
    first = spec['switch']
    changed = task['changed']
    rec['probe'] = []
    test = c98.probes(rec['end'],stationary(spec),task,batch[STEPS:],rec['probe'])
    before = sum(line.count('0') for line in rec['reports'][:first-1])
    outside = sum(sum(line[i]=='0' for i in N if i not in task['affected']) for line in rec['reports'][first-1:])
    cells = []
    for j in N:
        def target(t):
            return batch[t-1][2][j]^spec['gauge'][j]
        log = rec['logs'][j]
        attempts = []
        releases = []
        paid = accepted = 0
        for e in rec['events'][j]:
            t = e['decision']
            available = [u==v for u,v in e['checks'] if v is not None]
            paid += len(e['checks'])
            accepted += len(available)
            wrong = sum(v is not None and v!=target(i) for i,(_,v) in enumerate(e['checks'],e['wake']+1))
            result = used = None
            if e['restore']:
                releases.append(t)
                result = c98.status(e['slot'],j,task,spec['gauge'])
                if t<STEPS:
                    used = int(rec['sent'][t][j])==target(t+1)
            attempts.append(dict(wake=e['wake'],decision=t,restore=e['restore'],result=result,
                correct_use=used,samples=e['checks'],paid=len(e['checks']),matches=sum(available),accepted=len(available),
                bad_evidence=wrong,false=e['wake']<first or j not in changed))
        lessons = []
        for h in log:
            result = None
            if h['stop']:
                releases.append(h['stop'])
                result = c98.status(h['state'],j,task,spec['gauge'])
            lessons.append(dict(wake=h['wake'],attempts=len(h['trace']),anchor_error=h['anchor']!=target(h['wake']),
                                stop=h['stop'],result=result))
        done = bool(releases and attempts[-1]['decision']
                    and max(releases)>=attempts[-1]['decision'] and test['status'][j]==0)
        losses = [int(line[j]=='0')+int(line[j-2]=='0') for line in rec['reports'][first-1:]] if j in changed else []
        end = rec['end'][j]
        cells.append(dict(events=attempts,lessons=lessons,active=sum(e['attempts'] for e in lessons),
            checking=paid,accepted=accepted,untouched=end==spec['start'][j],
            identity=list(base.PAIRS[end[0]])==task['pairs'][j],correct=test['status'][j]==0,
            released=max(releases)-first+1 if done else None,first8=sum(losses[:8]),first32=sum(losses[:32]),
            live=sum(losses),late=sum(losses[-256:]),test=test['upper'][j]+test['upper'][j-2] if j in changed else 0))
    assert sum(c['test'] for c in cells)==test['test']
    assert sum(c['live'] for c in cells)+outside+before==sum(line.count('0') for line in rec['reports'])
    return dict(cells=cells,test=test,costs=rec['costs'],before=before,outside=outside)


def judge(layouts):
    result = {}
    for group,ids in GROUPS.items():
        batch = [layouts[str(seed)] for seed in ids]
        gates = {}
        preserved = True
        for row in batch:
            for case in CASES:
                r = row['metrics'][case]['Recall']
                for j,c in enumerate(r['cells']):
                    if j not in row['cases'][case]['changed']:
                        preserved &= c['untouched'] and not c['events']
                    preserved &= not any(e['false'] for e in c['events'])
                preserved &= not (r['before'] or r['outside'] or r['test']['collateral'])
        for case,kind in [('Return','returning'),('Novel','novel'),('Mixed','returning'),('Mixed','novel')]:
            selected = {a:[r['metrics'][case][a]['cells'][j] for r in batch for j in r['cases'][case][kind]]
                        for a in ARMS}
            def count(name,arm='Recall'):
                return sum(c[name] for c in selected[arm])
            n = len(selected['Recall'])
            if kind=='returning':
                restored = sum(any(e['restore'] and e['correct_use'] and e['result']==0 for e in c['events'])
                               for c in selected['Recall'])
                good = (10*restored>=9*n and count('test')==0 and
                    all(2*count(k)<=count(k,a) for k in ['first32','live'] for a in ['Relearn','Probe'])
                    and 2*(count('active')+count('checking'))<=count('active','Relearn'))
            else:
                false = sum(1 for c in selected['Recall'] for e in c['events'] if e['restore'] and e['result']!=0)
                good = (4*false<=n and count('live')<count('live','Blind') and
                    10*count('live')<=11*count('live','Relearn') and 20*count('test')<=n*2*TEST
                    and 20*count('late')<=n*2*256)
            gates[case+'-'+kind] = good
        result[group] = dict(preserved=preserved,gates=gates)
    return result


def run(seed,prior,archive,old,saved):
    start,replay_time = replay(old,saved)
    spec,rows = problem(seed,prior,archive,old,saved,start)
    records = dict(rows=[base.bits(x+extra) for x,extra in rows],cases={})
    spec['metrics'] = {}
    times = dict(replay=replay_time)
    for key,task in spec['cases'].items():
        batch = list(c98.episode(rows,stationary(spec),task))
        spec['metrics'][key] = {}
        records['cases'][key] = {}
        times[key] = {}
        for arm in ARMS:
            record,timing = train(arm,spec['start'],spec['slots'],spec['top'],spec['mapping'],c81.live(batch,False))
            times[key][arm] = timing
            metrics = score(record,spec,task,batch)
            records['cases'][key][arm] = record
            spec['metrics'][key][arm] = metrics
            if key=='Stay':
                assert not any(record['events']) and record['end']==spec['start'] and metrics['test']['exact']==8
    return str(seed),spec,records,times


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base','prior','start','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    archive = c81.anchors(args.base)
    _,history = c98.load(args.prior)
    prior,saved = pinned(args.start)
    layouts,evidence,cpu = {},{},{}
    with ProcessPoolExecutor(args.jobs) as pool:
        runs = pool.map(run,SEEDS,[archive[str(c95.parent(s))] for s in SEEDS],
                        [history[str(s)] for s in SEEDS],[prior[str(s)] for s in SEEDS],
                        [saved[str(s)] for s in SEEDS])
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

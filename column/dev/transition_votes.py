"""C85. Learn from changes without converting every error into a label offset."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path
from random import Random
from sys import getsizeof
from time import process_time

import relative_messages as c84
from relative_messages import base,c80,c81,c83,c79,old,six,N,SEEDS,LENGTH

ARMS = ('Integrated','Transitions')
FLIPS = (1,2,4)
PINS = dict(summary='0145bb300d4a869438ba3bc9a7ce01b01b636685693a5d256e8a39d8d954fd6c',
            evidence='d7cb74e8c701dc3183a134c6a8fb811479b3df0443c45f99da92827afb7e3f2c')
# One representative per complementary pair, with both arguments essential.
RULES = tuple(f for f in product(range(2),repeat=4)
              if not f[0] and f[:2]!=f[2:] and f[::2]!=f[1::2])


def pinned(folder):
    for name,pin in PINS.items():
        blob = (folder/(name+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==pin
        if name=='evidence':
            archive = json.loads(blob)
    return archive


def problem(seed,prior,reference):
    cfg,original,rows = c84.problem(seed,prior)
    assert original==reference['stream']
    del cfg['shuffle']
    layout,signs = cfg['layout'],cfg['signs']
    def scene(x,noise):
        y = [x[layout[j]]^x[layout[(j+1)%8]]^signs[j] for j in N]
        return x,noise,y,old.relations(y,2)
    walks = {1:rows[:LENGTH]}
    for k in FLIPS[1:]:
        rng = Random(f'transitions-{k}-{seed}')
        walk = [rows[0]]
        for _,noise,_,_ in walks[1][1:]:
            x = walk[-1][0].copy()
            for i in rng.sample(range(24),k):
                x[i] ^= 1
            walk.append(scene(x,noise))
        walks[k] = walk
    seen = {r[:24] for r in prior['lower']}
    for batch in prior['sources'].values():
        for r in batch:
            seen.update((r[:24],r[24:48]))
    for walk in walks.values():
        seen.update(base.bits(r[0]) for r in walk)
    rng = Random(f'transition-probes-{seed}')
    probes = []
    while len(probes)<1024:
        x = [rng.randrange(2) for _ in range(24)]
        raw = base.bits(x)
        if raw not in seen:
            seen.add(raw)
            probes.append(scene(x,[rng.randrange(2) for _ in range(16)]))
    return cfg,walks,probes


class Differences:
    """Five mismatch counts suffice. No saved labels or sequence replay."""
    def __init__(self,origin):
        self.origin = origin
        self.costs = [0]*len(RULES)
        self.seen = self.balance = self.cover = 0
        self.retired = False
        self.table = [None]*4
        self.table[origin] = 0

    def teach(self,a,b,toggle):
        prior = min(self.costs)
        self.seen += 1
        self.cover |= (1<<a)|(1<<b)
        for i,f in enumerate(RULES):
            self.costs[i] += f[a]^f[b]^toggle
        best = min(self.costs)
        self.retired = best>=3+self.seen//32
        self.balance = min(16,max(-16,self.balance+(-16 if best>prior else 1)))
        rules = [f for f,c in zip(RULES,self.costs,strict=True) if c==best]
        for i in range(4):
            choices = {f[i]^f[self.origin] for f in rules}
            self.table[i] = choices.pop() if len(choices)==1 else None

    def supported(self):
        return self.cover==15 and min(self.costs)==0 and None not in self.table

    def priority(self):
        return self.balance>=0,4-self.table.count(None),self.seen

    def entries(self):
        return ''.join('.' if x is None else str(x) for x in self.table)


class Resident(Differences):
    """Track live candidates, separately from the evaluator's disposable refits."""
    live = peak = 0

    def __init__(self,origin):
        super().__init__(origin)
        Resident.live += 1
        Resident.peak = max(Resident.peak,Resident.live)

    def __del__(self):
        Resident.live -= 1


class TransitionBank(six.Bank):
    def __init__(self,slots,x):
        self.origin = x
        self.created = 0
        super().__init__(slots)

    def reopen(self,slots):
        assert self.pending is None and len(slots)==4
        ids = [base.INDEX[p] for p in combinations(slots,2)]
        for k in self.cells.keys()-set(ids):
            del self.cells[k],self.keys[k]
        for k in ids:
            if k not in self.cells:
                self.cells[k] = Resident(base.patch(self.origin,k))
                self.keys[k] = self.priority(self.cells[k])
                self.created += 1
        self.connect(slots)

    def observe(self,previous,toggle):
        signals,_ = self.pending
        for i,pattern in signals:
            d = self.cells[i]
            d.teach(base.patch(previous,i),pattern,toggle)
            self.keys[i] = self.priority(d)
        self.lead = max(self.keys,key=self.keys.get)
        self.pending = None

    def digest(self):
        state = [[i,d.origin,d.costs,d.cover,d.entries(),d.seen,d.retired,d.balance,self.keys[i]]
                 for i,d in self.cells.items()]
        return sha256(base.data(state).encode()).hexdigest()


class TransitionNode(c80.Node):
    def __init__(self,slots,x):
        self.bank = TransitionBank(slots,x)
        self.counts = [0]*24
        self.previous = x

    def observe(self,x,toggle):
        self.bank.observe(self.previous,toggle)
        for i,v in enumerate(x):
            self.counts[i] += (v^self.previous[i])&toggle
        self.previous = x

    def ready(self):
        d = self.bank.cells[self.bank.lead]
        return d.seen>=32 and d.supported()

    def revise(self,t):
        ranked = sorted(range(24),key=self.counts.__getitem__,reverse=True)
        keep,decision = [],None
        if t>128:
            d = self.bank.cells[self.bank.lead]
            safe = d.supported()
            keep = list(base.PAIRS[self.bank.lead]) if safe else []
            decision = dict(seen=d.seen,errors=min(d.costs),supported=safe,
                            reserved=safe,override=bool(set(keep)-set(ranked[:4])))
            del d
        keep.extend([i for i in ranked if i not in keep][:4-len(keep)])
        keep.sort()
        self.bank.reopen(keep)
        return dict(links=keep,scores=dict(cochanges=self.counts.copy()),
                    decision=decision,digest=self.bank.digest())


def footprint(value):
    """Reachable Python objects, charging shared references once per snapshot."""
    counted = set()
    def size(obj):
        if id(obj) in counted:
            return 0
        counted.add(id(obj))
        total = getsizeof(obj)
        if isinstance(obj,dict):
            total += sum(size(k)+size(v) for k,v in obj.items())
        elif isinstance(obj,(list,tuple)):
            total += sum(size(k) for k in obj)
        elif hasattr(obj,'__dict__'):
            total += size(vars(obj))
        return total
    return size(value)


def train(initial,top,mapping,stream,delta):
    assert not (six.Cell.live or Resident.live)
    Resident.peak = six.Cell.peak = six.Cell.created = 0
    start = process_time()
    edges = c83.graph(top,mapping)
    logs = [dict(trace=[],blocks=[]) for _ in N]
    rec = dict(logs=logs,sent=[],upper=[],reports=[],broadcast=[],toggles=[])
    offsets = [0]*8
    integrated = None if delta else [0]*8
    previous = None
    snapshots = []
    for t,(x,noise,correctness,direct) in enumerate(stream,1):
        assert direct is None
        if t==1:
            nodes = [TransitionNode(slots,x) if delta else c80.Node(slots) for slots in initial]
            if not delta:
                for q in nodes:
                    q.sorter = c84.Changes()
        predictions = [q.predict(x) for q in nodes]
        sent = [predictions[j][0]^offsets[j] for j in N]
        upper = c81.predict_upper(top,mapping,sent,noise)
        failures = correctness(upper)
        answers = [u^v for u,v in zip(upper,failures,strict=True)]
        if previous is None:
            rec['rounds'] = c84.propagate(edges,mapping,answers)
            offsets = [q[1] for q in rec['rounds'][-1]]
            signal = answers
            toggles = [0]*8
        else:
            signal = [answers[j]^previous[j] for j in N]
            toggles = [signal[a]&signal[b] for (a,_),(b,_) in edges]
        previous = answers
        for k,v in zip(('sent','upper','reports','broadcast','toggles'),
                        (sent,upper,[1-v for v in failures],signal,toggles),strict=True):
            rec[k].append(base.bits(v))
        for j,q in enumerate(nodes):
            guess,entry = predictions[j]
            logs[j]['trace'].append(entry)
            if delta:
                q.observe(x,toggles[j])
            else:
                integrated[j] ^= toggles[j]
                q.feedback(x,guess==integrated[j])
        if t%128:
            continue
        for j,q in enumerate(nodes):
            b = dict(state=q.bank.state(),digest=q.bank.digest(),ready=q.ready(),
                     seen=q.bank.cells[q.bank.lead].seen,revision=None)
            logs[j]['blocks'].append(b)
            if t<LENGTH:
                b['revision'] = q.revise(t)
                if not delta:
                    scores = b['revision']['scores']
                    scores['cochanges'] = scores.pop('Adjusted')
        snapshots.append(footprint((nodes,integrated,offsets,previous,edges)))
    elapsed = process_time()-start
    assert t==LENGTH
    peak = Resident.peak if delta else six.Cell.peak
    assert peak==48
    created = sum(q.bank.created for q in nodes) if delta else six.Cell.created
    calls = 2*t*8
    rec['costs'] = dict(lower=calls,upper=t*8,observations=t*24*8,sorts=56,
        readiness=64,support=48,peak=peak,created=created,extra_previous=calls if delta else 0,
        initial_patterns=created if delta else 0,delta_tests=calls*5 if delta else 0,
        reports=t*8,broadcasts=t*16,packets=32,packet_bits=32*6,closure=16)
    return rec,dict(seconds=elapsed,bytes=snapshots)


def same_contacts(log,practice,j,target,inferred,toggles,initial):
    """Offline only. Reconstruct retained paid steps and refit both objectives."""
    k = base.INDEX[target]
    links = initial
    paid,history = [],[]
    for i,b in enumerate(log['blocks']):
        present = set(target)<=set(links)
        if not present:
            paid.clear()
        steps = [t for t in range(i*128,(i+1)*128) if k in log['trace'][t][0]]
        assert not steps or present
        paid.extend(steps)
        history.append(dict(present=present,checks=len(steps),retained=len(paid)))
        if b['revision']:
            links = b['revision']['links']
    if not present:
        return history,None
    d = Differences(base.patch(practice[0][0],k))
    m = base.Local(True)
    for i in paid:
        symbol = base.patch(practice[i][0],k)
        m.retired = None
        m.teach(symbol,inferred[i][j])
        d.teach(base.patch(practice[max(i-1,0)][0],k),symbol,int(toggles[i][j]))
    q = log['blocks'][-1]['state']
    return history,dict(Integrated=m.entries(),Transitions=d.entries(),errors=[m.minimum(),min(d.costs)],
                        chosen=q[0]==k,checks=len(paid))


def evaluate(rec,spec,practice,tests,arm):
    """Privileged truth and integrated error diagnostics stay outside train()."""
    offsets = [q[1] for q in rec['rounds'][-1]]
    first = practice[0][2]
    cumulative = [0]*8
    inferred,live = [],[0]*8
    bad,drift,ties,miss,extras,omitted = [[0]*8 for _ in range(6)]
    for i,(x,_,y,z) in enumerate(practice):
        for j in N:
            change = int(rec['toggles'][i][j])
            real = y[j]^practice[max(0,i-1)][2][j]
            bad[j] += change^real
            extras[j] += change>real
            omitted[j] += change<real
            cumulative[j] ^= change
            drift[j] += cumulative[j]^y[j]^first[j]
            phase = offsets[j] if i else 0
            miss[j] += int(rec['sent'][i][j])^phase^y[j]^first[j]
            live[i//128] += int(rec['upper'][i][j])^z[j]
            trace = rec['logs'][j]['trace'][i]
            ties[j] += trace[1][base.patch(x,trace[0][0])]=='.'
        inferred.append(cumulative.copy())
    cells = []
    for j,log in enumerate(rec['logs']):
        expected = tuple(sorted((spec['layout'][j],spec['layout'][(j+1)%8])))
        goal = c84.RULES[first[j]^spec['signs'][j]]
        history,refit = same_contacts(log,practice,j,expected,inferred,rec['toggles'],spec['initial'][j])
        final = log['blocks'][-1]['state']
        if refit and refit['chosen']:
            assert refit[arm]==final[1]
        for v,b in zip(history,log['blocks'],strict=True):
            q = b['state']
            v.update(pair=list(base.PAIRS[q[0]]),table=q[1],seen=b['seen'],ready=b['ready'],
                     exact=c84.status(q,spec,j)==first[j])
        cells.append(dict(blocks=history,goal=goal,target=list(expected),refit=refit,
                     toggles=bad[j],extras=extras[j],omitted=omitted[j],drift=drift[j],
                     ties=ties[j],errors=miss[j],false_checks=sum(v['ready'] and not v['exact'] for v in history)))
    states = [o['blocks'][-1]['state'] for o in rec['logs']]
    polarity = []
    for j,q in enumerate(states):
        bit = c84.status(q,spec,j)
        polarity.append(None if bit is None else bit^offsets[j])
    paths = [polarity[j] is not None and polarity[j]==polarity[(j+2)%8] for j in N]
    samples = []
    misses = [0]*8
    for i,(x,noise,y,z) in enumerate(tests):
        sent = [c80.forecast(states[j],x)^offsets[j] for j in N]
        samples.append((old.pack(spec['mapping'],sent,noise),z))
        if i<512:
            for j in N:
                misses[j] += y[j]^sent[j]
    rec['swaps'],detail = old.intervention(c79.frozen(spec['top']),samples[:512],samples[512:],spec['mapping'])
    swaps = {k:sum(d[k] for d in detail) for k in detail[0]}
    upper = [sum(int(line[j])^z[j] for line,(_,z) in
                 zip(rec['swaps']['normal'],samples[:512],strict=True)) for j in N]
    counts = []
    for cycle in spec['components']:
        exact = [sum(polarity[j]==bit for j in cycle) for bit in (0,1)]
        direct = sum(misses[j] for j in cycle)
        counts.append(dict(exact=exact,errors=[direct,2048-direct]))
    frozen = dict(polarity=polarity,paths=paths,counts=counts,literal=sum(misses),
        exact=sum(max(d['exact']) for d in counts),lower=sum(min(d['errors']) for d in counts),
        upper=upper,test=sum(upper),swaps=swaps)
    return dict(cells=cells,blocks=live,costs=rec['costs'],frozen=frozen)


def judge(layouts):
    decision = {}
    for k in map(str,FLIPS):
        checks = {}
        for seed,layout in layouts.items():
            stats = layout['stats'][k]
            a,b = (stats[arm] for arm in ARMS)
            row = dict(live=sum(a['blocks'])-sum(b['blocks']),
                       late=sum(a['blocks'][-2:])-sum(b['blocks'][-2:]),
                       frozen=a['frozen']['test']-b['frozen']['test'],
                       rules=b['frozen']['exact']-a['frozen']['exact'])
            for name,s in stats.items():
                f = s['frozen']
                swaps = f['swaps']
                ok = (f['exact']>=7 and sum(f['paths'])>=6 and max(f['lower'],f['test'])*10<=4096
                      and swaps['conflicts']>=1800 and swaps['joint']*5>=swaps['conflicts']*4
                      and swaps['noise_flips']*10<=4096)
                row[name] = dict(transfer=ok,useful=ok and sum(s['blocks'][-2:])*5<=2048)
            checks[seed] = row
        def wins(field):
            diffs = [r[field] for r in checks.values()]
            return min(diffs)>=0 and sum(v>0 for v in diffs)>=3
        def holds(field):
            return sum(r[field] for r in checks.values())>=0
        decision[k] = dict(checks=checks,practical=wins('live') and holds('late') and holds('frozen'),
                           frozen=wins('frozen') and holds('rules'))
    return decision


def run(seed,prior,reference):
    base_run = prior['records']['Ready']
    mapping = prior['mapping']
    top = [o['blocks'][-1]['state'] for o in base_run['logs'][8:]]
    assert all(c80.exact(top[j],mapping,j,2) for j in N)
    spec,walks,probes = problem(seed,prior,reference)
    spec.update(base=seed-400,prior=base_run['costs'],mapping=mapping,top=top,stats={})
    def encode(batch):
        return [base.bits(x+extra) for x,extra,_,_ in batch]
    evidence = dict(probes=encode(probes),walks={})
    cpu = {}
    for count,practice in walks.items():
        k = str(count)
        records,stats,times = {},{},{}
        for arm in ARMS:
            rec,times[arm] = train(spec['initial'],top,mapping,c81.live(practice,False),arm=='Transitions')
            records[arm] = rec
            if 'components' not in spec:
                roots = [p[0] for p in rec['rounds'][-1]]
                spec['components'] = [[j for j in N if roots[j]==r] for r in sorted(set(roots))]
                spec['rounds'] = rec['rounds']
            assert rec['rounds']==spec['rounds']
            if count==1 and arm=='Integrated':
                pinned_run = reference['records']['Change']
                for name in ('logs','rounds','broadcast'):
                    assert rec[name]==pinned_run[name]
            stats[arm] = evaluate(rec,spec,practice,probes,arm)
        for field in ('toggles','broadcast','rounds'):
            assert records['Integrated'][field]==records['Transitions'][field]
        spec['stats'][k],cpu[k] = stats,times
        evidence['walks'][k] = dict(rows=encode(practice),records=records)
    return str(seed),spec,evidence,cpu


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
    archive,history = c81.anchors(args.base),pinned(args.prior)
    layouts,evidence,cpu = {},{},{}
    with ProcessPoolExecutor(args.jobs) as pool:
        runs = pool.map(run,SEEDS,[archive[str(s-400)] for s in SEEDS],[history[str(s)] for s in SEEDS])
        for seed,report,rec,t in runs:
            layouts[seed],evidence[seed],cpu[seed] = report,rec,t
            print(seed,{k:[(q[a]['frozen']['exact'],q[a]['frozen']['test']) for a in ARMS]
                        for k,q in report['stats'].items()},flush=True)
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
    print('Pinned C80 and C84. Decisions',summary['decision'])


if __name__=='__main__':
    main()

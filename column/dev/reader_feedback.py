"""C81. Relearn a lower rule from the failures of its own frozen readers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from time import process_time

import local_readiness as c80
from local_readiness import base, old, six, N

ARMS = ('Readers','Direct','Lag','Frozen')
GROUPS = {'archive':(7401,7402,7901,7902,8001,8002,8003,8004),'fresh':(8101,8102)}
PINS = dict(evidence='5b3a8be71f587a3a5d09eb5bc5abe59d8f9a76d0656ed2edad04c8e4917518f4',
            summary='bf666c232dd079ea9a51bf546a3e377a3c29781d4904e924acb27a732593526f')
STEPS = 1280
ACTIVE = 1024
TEST = 512


def routes(top,mapping):
    """Only a physical message slot and its learned readers define the return wires."""
    pairs = [base.PAIRS[row[0]] for row in top]
    return [[i for i,pair in enumerate(pairs) if slot in pair] for slot in mapping[:8]]


def local_errors(readers,miss):
    return [miss[a] & miss[b] for a,b in readers]


def predict_upper(top,mapping,sent,noise):
    z = old.pack(mapping,sent,noise)
    return [c80.forecast(row,z) for row in top]


class Receiver:
    """A local clock, with one wake opportunity. No labels or layout information."""
    def __init__(self,state,slots,arm):
        self.state = state
        self.slots = slots
        self.arm = arm
        self.learner = None
        self.previous = None
        self.log = dict(wake=None,trace=[],blocks=[],targets=[])

    def predict(self,x):
        if self.learner is None:
            return c80.forecast(self.state,x)
        guess,item = self.learner.predict(x)
        self.log['trace'].append(item)
        return guess

    def observe(self,t,x,guess,failed,direct=None):
        if self.arm=='Frozen':
            return
        inferred = guess ^ failed
        if self.learner is None:
            if failed and self.log['wake'] is None:
                self.log['wake'] = t
                self.learner = c80.Node(self.slots)
                self.previous = inferred
            return
        if self.arm=='Direct':
            assert direct is not None
            correct = direct
        else:
            assert direct is None
            correct = (guess==self.previous) if self.arm=='Lag' else not failed
        self.previous = inferred
        self.log['targets'].append(guess ^ int(not correct))
        self.learner.feedback(x,correct)
        updates = len(self.log['trace'])
        if updates%128:
            return
        bank = self.learner.bank
        self.state = bank.state()
        block = dict(state=self.state,digest=bank.digest(),ready=None,
                     seen=bank.cells[bank.lead].seen,revision=None)
        self.log['blocks'].append(block)
        if updates==ACTIVE:
            self.learner = None
        else:
            block['revision'] = self.learner.revise(updates)


def live(rows,direct):
    """Restrict access to current correctness reports. No probe rows."""
    for x,extra,y,z in rows[:STEPS]:
        def errors(guesses,answers=z):
            return [a^b for a,b in zip(guesses,answers,strict=True)]
        def label(j,guess,answers=y):
            return guess==answers[j]
        yield x,extra,errors,label if direct else None


def train(arm,states,mapping,starts,scenes):
    assert not six.Cell.live
    six.Cell.created = six.Cell.peak = 0
    clock = process_time()
    readers = routes(states[8:],mapping)
    nodes = [Receiver(states[j],starts[j],arm) for j in N]
    messages,outputs,flags = [],[],[]
    for t,(x,noise,errors,label) in enumerate(scenes,1):
        lower = [q.predict(x) for q in nodes]
        upper = predict_upper(states[8:],mapping,lower,noise)
        failed = local_errors(readers,errors(upper))
        for j,q in enumerate(nodes):
            direct = None
            if arm=='Direct' and q.learner is not None:
                direct = label(j,lower[j])
            q.observe(t,x,lower[j],failed[j],direct)
        messages.append(base.bits(lower))
        outputs.append(base.bits(upper))
        flags.append(base.bits(failed))
    logs = [q.log for q in nodes]
    updates = sum(len(o['trace']) for o in logs)
    n = len(messages)
    costs = dict(updates=updates,train=2*updates,frozen=16*n-updates,upper_feedback=8*n,
                 returned=16*n,direct=updates if arm=='Direct' else 0,senders=24*updates,
                 ranks=sum(bool(b['revision']) for o in logs for b in o['blocks']),
                 peak=six.Cell.peak,created=six.Cell.created)
    return dict(logs=logs,messages=messages,outputs=outputs,flags=flags,costs=costs),process_time()-clock


def problems(seed,item):
    layout = item['layout']
    prior = {r[:24] for r in item['lower']}
    for batch in item['sources'].values():
        for r in batch:
            prior.update([r[:24],r[24:48]])
    for j in [*N,None]:
        key = str(j) if j is not None else 'static'
        rng = Random(f'feedback-{seed}-{key}')
        change = None
        if j is not None:
            pair = [layout[j],layout[(j+1)%8]]
            after = rng.randint(1,128)
            side = rng.randrange(2)
            pair[side] = rng.choice(layout[8:])
            change = dict(j=j,after=after,pair=sorted(pair))
        data,rows = [],[]
        for i in range(STEPS+TEST):
            while True:
                x = [rng.randrange(2) for _ in range(24)]
                bits = base.bits(x)
                if bits not in prior:
                    prior.add(bits)
                    break
            extra = [rng.randrange(2) for _ in range(16)]
            y = old.relations([x[h] for h in layout[:8]],1)
            if change and i>=after:
                y[j] = x[pair[0]] ^ x[pair[1]]
            rows.append((x,extra,y,old.relations(y,2)))
            data.append(bits+base.bits(extra))
        yield key,dict(change=change,data=data),rows


def diagnose(states,mapping):
    """Diagnostic flips are scored once without feedback to any learner."""
    top = states[8:]
    readers = routes(top,mapping)
    cases = []
    for parity in (0,1):
        for mask in product((0,1),repeat=4):
            errors = [0]*8
            errors[parity::2] = mask
            cases.append(errors)
    rows = [None]*len(cases)
    def decode(sent):
        return predict_upper(top,mapping,sent,[0]*16)
    for truth in product((0,1),repeat=8):
        target = decode(list(truth))
        for k,errors in enumerate(cases):
            sent = [truth[j]^errors[j] for j in N]
            misses = [q^target[i] for i,q in enumerate(decode(sent))]
            flags = local_errors(readers,misses)
            repaired = [sent[j]^flags[j] for j in N]
            row = dict(errors=base.bits(errors),misses=base.bits(misses),flags=base.bits(flags),
                       exact=flags==errors,restored=decode(repaired)==target)
            assert rows[k] is None or row==rows[k]
            rows[k] = row
    return rows


def assess(rec,rows,states,mapping,change):
    logs = rec['logs']
    starts = [o['wake'] for o in logs]
    changed = change is not None
    j = change['j'] if changed else None
    cutoff = change['after'] if changed else STEPS
    affected = [j,(j-2)%8] if changed else []
    low = list(states[:8])
    for h,log in enumerate(logs):
        if log['blocks']:
            low[h] = log['blocks'][-1]['state']
    live,test = [],[]
    wrong = before = unrelated = bad_lower = 0
    ties = []
    for i,(x,extra,y,z) in enumerate(rows):
        if i<STEPS:
            sent = list(map(int,rec['messages'][i]))
            upper = list(map(int,rec['outputs'][i]))
            flags = list(map(int,rec['flags'][i]))
            wrong += sum(a^b^c for a,b,c in zip(sent,y,flags,strict=True))
        else:
            sent = [c80.forecast(q,x) for q in low]
            upper = predict_upper(states[8:],mapping,sent,extra)
        bad_lower += sum(sent[k]^y[k] for k in N if i<cutoff or k!=j)
        if i<cutoff:
            before += sum(a^b for a,b in zip(upper,z,strict=True))
            continue
        unrelated += sum(upper[k]^z[k] for k in N if k not in affected)
        scores = live if i<STEPS else test
        scores.extend(upper[k]^z[k] for k in affected)
        if changed:
            table = low[j]
            if i<STEPS:
                table = states[j]
                wake = starts[j]
                if wake is not None and i>=wake:
                    if i-wake<len(logs[j]['trace']):
                        ids,*rest = logs[j]['trace'][i-wake]
                        table = [ids[0],*rest]
                    else:
                        table = low[j]
            ties.append(table[1][base.patch(x,table[0])]=='.')
    def exact(s):
        return list(base.PAIRS[s[0]])==change['pair'] and s[1]=='0110'
    blocks = []
    if changed:
        for b in logs[j]['blocks']:
            q = b['state']
            blocks.append(dict(pair=list(base.PAIRS[q[0]]),votes=q[1],exact=exact(q)))
    wake = starts[j] if changed else None
    delay = wake-cutoff if wake is not None else None
    false = sum(t is not None and (h!=j or t<=cutoff) for h,t in enumerate(starts))
    stable = next((128*(k+1) for k in range(len(blocks))
                   if all(z['exact'] for z in blocks[k:])),None)
    return dict(wakes=starts,false=false,delay=delay,stable=stable,blocks=blocks,
                exact=exact(low[j]) if changed else None,inference=wrong,before=before,
                other=unrelated,other_lower=bad_lower,changed_ties=sum(ties[:-TEST]),
                test_ties=sum(ties[-TEST:]),live=sum(live),late=sum(live[-512:]),
                test=sum(test),costs=rec['costs']),(live,test)


def compare(a,b):
    return {k:dict(saved=sum(u<v for u,v in zip(x,y,strict=True)),
                   lost=sum(u>v for u,v in zip(x,y,strict=True)))
            for k,x,y in zip(('live','test'),a,b,strict=True)}


def run(seed,archive):
    key = str(seed)
    ready_time = None
    if archive is None:
        item,rows,_ = c80.problem(seed)
        start,ready_time = c80.train('Ready',item,rows)
        item['records'] = {'Ready':start}
    else:
        item = archive
        start = item['records']['Ready']
    mapping = item['mapping']
    states = [o['blocks'][-1]['state'] if o['blocks'] else None for o in start['logs']]
    ok = [bool(q and c80.exact(q,item['layout'] if j<8 else mapping,j%8,1 if j<8 else 2))
          for j,q in enumerate(states)]
    evidence = dict(fresh=item if archive is None else None,cases={})
    layout = dict(ok=ok,start=start['costs'],mapping=mapping,states=states,cases={})
    times = dict(ready=ready_time,cases={})
    if not all(ok):
        assert archive is None
        return key,layout,evidence,times
    layout.update(readers=routes(states[8:],mapping),pairs=[list(base.PAIRS[q[0]]) for q in states],
                  cycles=diagnose(states,mapping))
    for name,data,rows in problems(seed,item):
        rec,stats,diffs,errors = {},{},{},{}
        times['cases'][name] = {}
        for arm in ARMS:
            rec[arm],times['cases'][name][arm] = train(arm,states,mapping,item['initial'],
                                                      live(rows,arm=='Direct'))
            stats[arm],errors[arm] = assess(rec[arm],rows,states,mapping,data['change'])
            if arm!='Readers':
                diffs[arm] = compare(errors['Readers'],errors[arm])
        match = all(rec['Readers'][k]==rec['Direct'][k] for k in rec['Readers'] if k!='costs')
        for arm in ('Direct','Lag'):
            assert stats[arm]['wakes']==stats['Readers']['wakes']
            for k in ('train','frozen','ranks','peak','senders','updates'):
                assert stats[arm]['costs'][k]==stats['Readers']['costs'][k]
        layout['cases'][name] = dict(change=data['change'],stats=stats,match=match,comparisons=diffs)
        data['records'] = rec
        evidence['cases'][name] = data
    return key,layout,evidence,times


def decide(layouts):
    decision = {}
    for label,seeds in GROUPS.items():
        cases = [c for seed in seeds for c in layouts[str(seed)]['cases'].values()]
        active = [c for c in cases if c['change']]
        n = len(active)
        clean = all(c['match'] and all(not any(a[k] for k in
                   ('false','inference','before','other','other_lower')) for a in c['stats'].values())
                    for c in cases)
        complete = all(c['stats']['Readers']['delay'] and
                       c['stats']['Readers']['costs']['updates']==ACTIVE for c in active)
        scores = {a:{k:sum(c['stats'][a][k] for c in active)
                     for k in ('exact','live','late','test')} for a in ARMS}
        r = scores['Readers']
        better = all(r[k]<scores[a][k] for k in ('live','test') for a in ('Frozen','Lag'))
        reaches = n>0 and r['exact']*8>=7*n and r['late']*5<=512*n and r['test']*10<=1024*n
        decision[label] = dict(n=n,denominator=2*sum(STEPS-c['change']['after'] for c in active),
            clean=clean,complete=complete,scores=scores,
            verdict='inconclusive' if n<8*len(seeds) else
                ('pass' if clean and complete and better and reaches else 'fail'))
    return decision


def anchors(path):
    for name,pin in PINS.items():
        content = (path/(name+'.json')).read_bytes()
        assert sha256(content).hexdigest()==pin
        if name=='evidence':
            archive = json.loads(content)
    for k,item in archive.items():
        assert int(k) in GROUPS['archive']
        item['records'] = {'Ready':item['records']['Ready']}
    return archive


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
    seeds = [s for seq in GROUPS.values() for s in seq]
    archive = anchors(args.base)
    cases,logs,times = {},{},{}
    with ProcessPoolExecutor(args.jobs) as pool:
        for k,s,d,t in pool.map(run,seeds,[archive.get(str(s)) for s in seeds]):
            cases[k],logs[k],times[k] = s,d,t
            print(k,sum(s['ok']),[sum(u['stats'][a]['test'] for u in s['cases'].values())
                                  for a in ARMS],flush=True)
    summary = dict(layouts=cases,decision=decide(cases))
    payload = base.data(summary)
    viewer = Path(__file__).with_suffix('.html.in').read_text().replace('@DATA@',payload)
    files = {'summary.json':payload,'evidence.json':base.data(logs),'resources.json':base.data(times),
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

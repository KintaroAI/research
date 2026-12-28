"""C84. Infer target changes locally, then reconcile signs through the learned readers."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import learning_from_anchors as c83
from learning_from_anchors import c80,c81,c79,base,old,six,N

SEEDS = (8401,8402,8403,8404)
ARMS = ('Change','Ordinary','Shuffled')
LENGTH = 1024
RULES = ('0110','1001')


def problem(seed,prior):
    rng = Random(f'walk-{seed}')
    layout = rng.sample(range(24),24)
    signs = [rng.randrange(2) for _ in N]
    initial = [sorted(rng.sample(range(24),4)) for _ in N]
    known = {s[:24] for s in prior['lower']}
    for batch in prior['sources'].values():
        for s in batch:
            known.update([s[:24],s[24:48]])
    rows,data = [],[]
    for i in range(LENGTH+1024):
        if i and i<LENGTH:
            x = rows[-1][0].copy()
            x[rng.randrange(24)] ^= 1
        else:
            while True:
                x = [rng.randrange(2) for _ in range(24)]
                if not i or base.bits(x) not in known:
                    break
        raw = base.bits(x)
        known.add(raw)
        extra = [rng.randrange(2) for _ in range(16)]
        y = [x[layout[j]]^x[layout[(j+1)%8]]^signs[j] for j in N]
        rows.append((x,extra,y,old.relations(y,2)))
        data.append(raw+base.bits(extra))
    perm = list(range(1,LENGTH))
    rng.shuffle(perm)
    return dict(layout=layout,initial=initial,signs=signs,shuffle=[0]+perm),data,rows


class Changes:
    """Drop-in ranking for C80. Never supplied the step or a change index."""
    def __init__(self):
        self.counts = [0]*24
        self.previous = None

    def observe(self,x,answer,total):
        if self.previous is not None:
            raw,last = self.previous
            for j,(u,v) in enumerate(zip(x,raw,strict=True)):
                self.counts[j] += (u!=v) and (answer!=last)
        self.previous = (x,answer)

    def order(self):
        return {'Adjusted':self.counts.copy()}


def propagate(edges,mapping,first):
    """A packet carries a public address and the XOR difference to that address."""
    current = [[mapping[j],0] for j in N]
    rounds = [current]
    for _ in range(2):
        following = []
        for j,ports in enumerate(edges):
            candidates = [current[j]]
            for reader,neighbor in ports:
                root,offset = current[neighbor]
                candidates.append([root,offset^first[reader]])
            low = min(x[0] for x in candidates)
            values = {x[1] for x in candidates if x[0]==low}
            if len(values)!=1:
                raise ValueError('Contradictory offsets')
            following.append([low,values.pop()])
        rounds.append(following)
        current = following
    for j,ports in enumerate(edges):
        for reader,neighbor in ports:
            if current[j][1]^current[neighbor][1]!=first[reader]:
                raise ValueError('Inconsistent edge')
    return rounds


def train(initial,top,mapping,stream,ordinary=False):
    assert not six.Cell.live
    six.Cell.peak = six.Cell.created = 0
    start = process_time()
    edges = c83.graph(top,mapping)
    nodes = [c80.Node(slots) for slots in initial]
    if not ordinary:
        for node in nodes:
            node.sorter = Changes()
    logs = [dict(trace=[],blocks=[]) for _ in N]
    rec = dict(logs=logs,sent=[],upper=[],reports=[],broadcast=[],relative=[])
    relative = [0]*8
    previous = None
    for t,(x,noise,correctness,direct) in enumerate(stream,1):
        assert direct is None
        predictions = [q.predict(x) for q in nodes]
        sent = [u[0] for u in predictions]
        upper = c81.predict_upper(top,mapping,sent,noise)
        failures = correctness(upper)
        truth = [u^v for u,v in zip(upper,failures,strict=True)]
        if previous is None:
            first = truth
            signal = first
        else:
            signal = [u^v for u,v in zip(truth,previous,strict=True)]
            for j,((a,_),(b,_)) in enumerate(edges):
                relative[j] ^= signal[a]&signal[b]
        previous = truth
        rec['sent'].append(base.bits(sent))
        rec['upper'].append(base.bits(upper))
        rec['reports'].append(base.bits([1-v for v in failures]))
        rec['broadcast'].append(base.bits(signal))
        rec['relative'].append(base.bits(relative))
        for j,node in enumerate(nodes):
            guess,entry = predictions[j]
            node.feedback(x,guess==relative[j])
            logs[j]['trace'].append(entry)
            if t%128:
                continue
            b = dict(state=node.bank.state(),digest=node.bank.digest(),ready=node.ready(),
                     seen=node.bank.cells[node.bank.lead].seen,revision=None)
            logs[j]['blocks'].append(b)
            if t<LENGTH:
                b['revision'] = node.revise(t)
                if not ordinary:
                    scores = b['revision']['scores']
                    scores['cochanges'] = scores.pop('Adjusted')
    rec['rounds'] = propagate(edges,mapping,first)
    elapsed = process_time()-start
    assert t==LENGTH
    rec['costs'] = dict(lower=2*t*8,upper=t*8,observations=t*24*8,sorts=56,
        readiness=64,support=48,peak=six.Cell.peak,created=six.Cell.created,
        reports=t*8,broadcasts=t*16,packets=32,packet_bits=32*6,closure=16)
    return rec,elapsed


def status(q,spec,j):
    """0 and 1 are the direct and complemented target. Missing votes never count."""
    order = spec['layout']
    valid = set(base.PAIRS[q[0]])=={order[j],order[(j+1)%8]}
    if valid and q[1] in RULES:
        return RULES.index(q[1])^spec['signs'][j]
    return None


def evaluate(rec,spec,practice,tests):
    evidence,detail = {},{}
    mapping,top = spec['mapping'],spec['top']
    first = practice[0][2]
    live,misses,toggles,errors,ties = [],[0]*8,[0]*8,[0]*8,[0]*8
    previous = [0]*8
    for i,(x,_,y,z) in enumerate(practice):
        aims = list(map(int,rec['relative'][i]))
        high = list(map(int,rec['upper'][i]))
        if not i%128:
            live.append(0)
        live[-1] += sum(a^b for a,b in zip(high,z,strict=True))
        for j,v in enumerate(aims):
            q = rec['logs'][j]['trace'][i]
            ties[j] += q[1][base.patch(x,q[0][0])]=='.'
            errors[j] += int(rec['sent'][i][j])^y[j]^first[j]
            misses[j] += v^y[j]^first[j]
            if i:
                toggles[j] += previous[j]^v^y[j]^practice[i-1][2][j]
        previous = aims
    cells = []
    for j,o in enumerate(rec['logs']):
        blocks = []
        for k,b in enumerate(o['blocks'],1):
            q = b['state']
            blocks.append(dict(pair=list(base.PAIRS[q[0]]),table=q[1],seen=b['seen'],
                               ready=b['ready'],exact=status(q,spec,j)==first[j]))
        first_ready = next((i for i,v in enumerate(blocks) if v['ready']),None)
        stable = next((128*(i+1) for i in range(8)
                       if all(v['ready'] and v['exact'] for v in blocks[i:])),None)
        cells.append(dict(blocks=blocks,toggles=toggles[j],targets=misses[j],ties=ties[j],
             errors=errors[j],first=None if first_ready is None else 128*(first_ready+1),
             false=first_ready is not None and not blocks[first_ready]['exact'],stable=stable,
             false_checks=sum(b['ready'] and not b['exact'] for b in blocks)))
    final = [o['blocks'][-1]['state'] for o in rec['logs']]
    raw = [[c80.forecast(q,x) for q in final] for x,_,_,_ in tests]
    for key,round_ in [('before',rec['rounds'][0]),('after',rec['rounds'][-1])]:
        offsets = [q[1] for q in round_]
        polarity = []
        for j,q in enumerate(final):
            delta = status(q,spec,j)
            polarity.append(None if delta is None else delta^offsets[j])
        paths = [polarity[j] is not None and polarity[j]==polarity[(j+2)%8] for j in N]
        misses = [0]*8
        samples = []
        for i,((_,extra,y,z),guesses) in enumerate(zip(tests,raw,strict=True)):
            sent = [u^v for u,v in zip(guesses,offsets,strict=True)]
            if i<512:
                for j in N:
                    misses[j] += y[j]^sent[j]
            samples.append((old.pack(mapping,sent,extra),z))
        result,details = old.intervention(c79.frozen(top),samples[:512],samples[512:],mapping)
        evidence[key] = result
        swaps = {k:sum(d[k] for d in details) for k in details[0]}
        upper = [sum(int(line[j])^z[j] for line,(_,z) in
                     zip(result['normal'],samples[:512],strict=True)) for j in N]
        counts = []
        for cycle in spec['components']:
            exact = [sum(polarity[j]==bit for j in cycle) for bit in (0,1)]
            direct = sum(misses[j] for j in cycle)
            counts.append(dict(exact=exact,errors=[direct,2048-direct]))
        detail[key] = dict(polarity=polarity,paths=paths,counts=counts,literal=sum(misses),
                    exact=sum(max(d['exact']) for d in counts),lower=sum(min(d['errors']) for d in counts),
                    upper=upper,test=sum(upper),swaps=swaps)
    rec['swaps'] = evidence
    return dict(cells=cells,blocks=live,first=first,rounds=rec['rounds'],costs=rec['costs'],**detail)


def judge(layouts):
    checks = {}
    for seed,q in layouts.items():
        c,a,s = (q['stats'][arm] for arm in ARMS)
        aligned = c['after']
        z = aligned['swaps']
        success = (not any(v['targets'] or v['toggles'] for v in c['cells'])
            and aligned['exact']>=7 and sum(aligned['paths'])>=6
            and max(aligned['lower'],aligned['test'])*10<=4096 and z['conflicts']>=1800
            and z['joint']*5>=4*z['conflicts'] and z['noise_flips']*10<=4096)
        def exact256(r):
            return sum(v['blocks'][1]['exact'] for v in r['cells'])
        order = (sum(v['targets'] for v in s['cells'])>sum(v['targets'] for v in c['cells'])
                 and aligned['test']<s['after']['test'])
        checks[seed] = dict(success=success,sign_gain=c['before']['test']-aligned['test'],
                  speed=exact256(c)-exact256(a),final=a['after']['test']-aligned['test'],order=order)
    def wins(k,n):
        vals = [r[k] for r in checks.values()]
        return min(vals)>=0 and sum(v>0 for v in vals)>=n
    needed = any(any(q['stats']['Change']['rounds'][-1][j][1] for j in N) for q in layouts.values())
    return dict(checks=checks,passed=all(r['success'] for r in checks.values()),
                signs=wins('sign_gain',1) if needed else None,order=all(r['order'] for r in checks.values()),
                speed=wins('speed',3),final=wins('final',3))


def run(seed,prior):
    mapping = prior['mapping']
    base_run = prior['records']['Ready']
    top = [o['blocks'][-1]['state'] for o in base_run['logs'][8:]]
    assert all(c80.exact(top[j],mapping,j,2) for j in N)
    spec,stream,rows = problem(seed,prior)
    spec.update(base=seed-400,prior=base_run['costs'],mapping=mapping,top=top)
    stats,records,times = {},{},{}
    for arm in ARMS:
        practice = ([rows[i] for i in spec['shuffle']] if arm=='Shuffled' else rows[:LENGTH])
        rec,times[arm] = train(spec['initial'],top,mapping,c81.live(practice,False),arm=='Ordinary')
        records[arm] = rec
        # Group by the elected physical slots for evaluation only.
        if 'components' not in spec:
            roots = [p[0] for p in rec['rounds'][-1]]
            spec['components'] = [[j for j in N if roots[j]==r] for r in sorted(set(roots))]
            assert list(map(len,spec['components']))==[4,4]
        stats[arm] = evaluate(rec,spec,practice,rows[LENGTH:])
    assert records['Change']['relative']==records['Ordinary']['relative']
    assert all(r['rounds']==records['Change']['rounds'] for r in records.values())
    assert all(all(q['costs'][k]==records['Change']['costs'][k] for k in q['costs'] if k!='created')
               for q in records.values())
    spec['stats'] = stats
    return str(seed),spec,dict(stream=stream,records=records),times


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
        for seed,report,rec,t in pool.map(run,SEEDS,[archive[str(s-400)] for s in SEEDS]):
            layouts[seed],evidence[seed],cpu[seed] = report,rec,t
            print(seed,{a:(q['after']['exact'],q['after']['test']) for a,q in report['stats'].items()},flush=True)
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

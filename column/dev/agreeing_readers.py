"""C87. Withhold an ambiguous transition when only one learned reader changes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import transition_votes as c85
from transition_votes import c84,base,c80,c81,c83,c79,old,N,LENGTH,FLIPS

ARMS = ('All','Agree','Shuffled')
GROUPS = dict(replay=c85.SEEDS,fresh=(8701,8702))
SEEDS = GROUPS['replay']+GROUPS['fresh']
PINS = dict(summary='b4a88ab6918b63ceed6d51ec4fe67ab915c273bd7d89d784587b57467e49f781',
            evidence='46a8ff394019ab6d9814319c8361e8fcd0203d93ffcbf88faa9fb361437a0710')


def pinned(folder):
    for key,pin in PINS.items():
        blob = (folder/(key+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==pin
        if key=='evidence':
            records = json.loads(blob)
    return records


def shuffle(seed,k,agreed):
    """Offline count-matched control. Hide original times within each block."""
    mask = [[0]*8 for _ in range(LENGTH)]
    mask[0] = [1]*8
    for start in range(0,LENGTH,128):
        block = range(max(1,start),start+128)
        for j in N:
            n = sum(int(agreed[t][j]) for t in block)
            for t in Random(f'agree-{seed}-{k}-{j}-{start}').sample(block,n):
                mask[t][j] = 1
    return list(map(base.bits,mask))


def learn(node,x,change,keep):
    if keep:
        node.observe(x,change)
        return
    # Keep time and sender statistics advancing despite withholding the lesson.
    node.bank.pending = None
    for i,v in enumerate(x):
        node.counts[i] += (v^node.previous[i])&change
    node.previous = x


def train(initial,top,mapping,stream,arm,mask=None):
    assert not c85.Resident.live and (arm=='Shuffled')==(mask is not None)
    c85.Resident.peak = 0
    start = process_time()
    edges = c83.graph(top,mapping)
    logs = [dict(trace=[],blocks=[]) for _ in N]
    rec = dict(logs=logs,sent=[],upper=[],reports=[],broadcast=[],toggles=[],accepted=[])
    offsets = [0]*8
    previous = None
    snapshots = []
    updates = 0
    for t,(x,noise,correctness,direct) in enumerate(stream,1):
        assert direct is None
        if t==1:
            nodes = [c85.TransitionNode(slots,x) for slots in initial]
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
            keep = [1]*8
        else:
            signal = [answers[j]^previous[j] for j in N]
            toggles = [signal[a]&signal[b] for (a,_),(b,_) in edges]
            if arm=='Agree':
                keep = [int(signal[a]==signal[b]) for (a,_),(b,_) in edges]
            elif arm=='Shuffled':
                keep = list(map(int,mask[t-1]))
            else:
                keep = [1]*8
        previous = answers
        for name,v in zip(('sent','upper','reports','broadcast','toggles','accepted'),
                        (sent,upper,[1-v for v in failures],signal,toggles,keep),strict=True):
            rec[name].append(base.bits(v))
        updates += 2*sum(keep)
        for j,q in enumerate(nodes):
            logs[j]['trace'].append(predictions[j][1])
            learn(q,x,toggles[j],keep[j])
        if t%128:
            continue
        for j,q in enumerate(nodes):
            b = dict(state=q.bank.state(),digest=q.bank.digest(),ready=q.ready(),
                     seen=q.bank.cells[q.bank.lead].seen,revision=q.revise(t) if t<LENGTH else None)
            logs[j]['blocks'].append(b)
        snapshots.append(c85.footprint((nodes,None,offsets,previous,edges,mask)))
    elapsed = process_time()-start
    assert t==LENGTH and c85.Resident.peak==48
    created = sum(q.bank.created for q in nodes)
    rec['costs'] = dict(lower=2*t*8,upper=t*8,observations=t*24*8,sorts=56,
        readiness=64,support=48,peak=c85.Resident.peak,created=created,extra_previous=updates,
        initial_patterns=created,delta_tests=updates*5,
        reports=t*8,broadcasts=t*16,packets=32,packet_bits=32*6,closure=16)
    return rec,dict(seconds=elapsed,bytes=snapshots)


def refit(log,practice,j,target,records,initial):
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
        history.append(dict(present=present,checks=len(steps),
                updates={a:sum(int(records[a]['accepted'][t][j]) for t in steps) for a in ARMS}))
        if b['revision']:
            links = b['revision']['links']
    if not present:
        return history,None
    detail = dict(chosen=log['blocks'][-1]['state'][0]==k,checks=len(paid))
    for arm,r in records.items():
        d = c85.Differences(base.patch(practice[0][0],k))
        for t in paid:
            if r['accepted'][t][j]=='1':
                d.teach(base.patch(practice[max(0,t-1)][0],k),base.patch(practice[t][0],k),
                        int(r['toggles'][t][j]))
        detail[arm] = dict(table=d.entries(),errors=min(d.costs),seen=d.seen)
    return history,detail


def evaluate(records,spec,practice,tests,arm):
    rec = records[arm]
    first = practice[0][2]
    live = [s.count('0') for s in rec['reports']]
    live = [sum(live[t:t+128]) for t in range(0,LENGTH,128)]
    cells = []
    for j,log in enumerate(rec['logs']):
        expected = tuple(sorted((spec['layout'][j],spec['layout'][(j+1)%8])))
        goal = c84.RULES[first[j]^spec['signs'][j]]
        history,fit = refit(log,practice,j,expected,records,spec['initial'][j])
        if fit and fit['chosen']:
            assert fit[arm]['table']==log['blocks'][-1]['state'][1]
        for v,b in zip(history,log['blocks'],strict=True):
            q = b['state']
            v.update(pair=list(base.PAIRS[q[0]]),table=q[1],seen=b['seen'],ready=b['ready'],
                     exact=c84.status(q,spec,j)==first[j])
        kept = [[0]*4 for _ in (0,1)]
        for i in range(1,LENGTH):
            real = practice[i][2][j]^practice[i-1][2][j]
            guess = int(rec['toggles'][i][j])
            kept[int(rec['accepted'][i][j])][2*real+guess] += 1
        cells.append(dict(blocks=history,goal=goal,target=list(expected),refit=fit,
                    withheld=kept[0],accepted=kept[1],false_checks=sum(v['ready'] and not v['exact'] for v in history)))
    offsets = [q[1] for q in rec['rounds'][-1]]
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
    report = {}
    for k in map(str,FLIPS):
        checks = {}
        for seed,s in layouts.items():
            values = {}
            for name,v in s['stats'][k].items():
                f = v['frozen']
                z = f['swaps']
                transfer = (f['exact']>=7 and sum(f['paths'])>=6 and max(f['test'],f['lower'])*10<=4096
                            and z['conflicts']>=1800 and z['joint']*5>=4*z['conflicts']
                            and z['noise_flips']*10<=4096)
                late = sum(v['blocks'][6:])
                values[name] = dict(transfer=transfer,useful=transfer and late*5<=2048,
                    rules=f['exact'],live=sum(v['blocks']),late=late,test=f['test'])
            checks[seed] = values
        def wins(name,key,guard):
            for group,seeds in GROUPS.items():
                def diff(field):
                    return [checks[str(s)][name][field]-checks[str(s)]['Agree'][field] for s in seeds]
                delta = diff(key)
                if min(delta)<0 or sum(v>0 for v in delta)<(3 if group=='replay' else 2):
                    return False
                if sum(diff(guard))*(1 if guard=='late' else -1)<0:
                    return False
            return True
        comparisons = {name:dict(live=wins(name,'live','late'),frozen=wins(name,'test','rules'))
                       for name in ('All','Shuffled')}
        report[k] = dict(checks=checks,comparisons=comparisons,
                         timing=all(q['frozen'] for q in comparisons.values()),
                         live=all(q['live'] for q in comparisons.values()))
    return report


def run(seed,prior,reference):
    base_run = prior['records']['Ready']
    mapping = prior['mapping']
    top = [o['blocks'][-1]['state'] for o in base_run['logs'][8:]]
    assert all(c80.exact(top[j],mapping,j,2) for j in N)
    source = c84.problem(seed,prior)[1]
    spec,walks,probes = c85.problem(seed,prior,dict(stream=source))
    spec.update(base=8000+seed%100,prior=base_run['costs'],mapping=mapping,top=top,stats={})
    def encode(batch):
        return [base.bits(x+extra) for x,extra,_,_ in batch]
    evidence = dict(stream=source,probes=encode(probes),walks={})
    cpu = {}
    for count,practice in walks.items():
        k = str(count)
        records,times = {},{}
        for arm in ARMS:
            mask = None
            if arm=='Shuffled':
                start = process_time()
                mask = shuffle(seed,k,records['Agree']['accepted'])
                seconds = process_time()-start
            rec,times[arm] = train(spec['initial'],top,mapping,c81.live(practice,False),arm,mask)
            if mask is not None:
                times[arm]['shuffle'] = seconds
            records[arm] = rec
            if 'components' not in spec:
                roots = [p[0] for p in rec['rounds'][-1]]
                spec['components'] = [[j for j in N if roots[j]==r] for r in sorted(set(roots))]
                spec['rounds'] = rec['rounds']
            assert rec['rounds']==spec['rounds']
            for field in ('toggles','broadcast'):
                assert rec[field]==records['All'][field]
        assert records['Agree']['costs']['extra_previous']==records['Shuffled']['costs']['extra_previous']
        spec['stats'][k] = {a:evaluate(records,spec,practice,probes,a) for a in ARMS}
        cpu[k] = times
        evidence['walks'][k] = dict(rows=encode(practice),records=records)
        if reference is not None:
            assert reference['probes']==evidence['probes']
            assert reference['walks'][k]['rows']==evidence['walks'][k]['rows']
            replay = {n:v for n,v in records['All'].items() if n!='accepted'}
            assert replay==reference['walks'][k]['records']['Transitions']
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
        runs = pool.map(run,SEEDS,[archive[str(8000+s%100)] for s in SEEDS],[history.get(str(s)) for s in SEEDS])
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
    for k,row in summary['decision'].items():
        print(k,row['comparisons'])


if __name__=='__main__':
    main()

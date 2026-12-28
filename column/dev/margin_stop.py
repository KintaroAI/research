"""C89. Freeze a supported lower rule locally despite imperfect reader agreement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from random import Random
from time import process_time

import agreeing_readers as c87
from agreeing_readers import c85,c84,base,c80,c81,c83,c79,old,N,LENGTH,FLIPS

ARMS = ('Never','Margin','Yoked')
GROUPS = dict(replay=c87.SEEDS,fresh=(8901,8902))
SEEDS = GROUPS['replay']+GROUPS['fresh']
PINS = dict(summary='b18e3bdac1b1ded0a0d0ee25c2b1bc6fdbca30bad4c54c6b2acbe8404cc6dd3e',
            evidence='eaff6e213bfc8a691fadeca17b97505a30d0a9e8625840eba54b4231221112ae')


def pinned(folder):
    for key,pin in PINS.items():
        blob = (folder/(key+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==pin
        if key=='evidence':
            records = json.loads(blob)
    return records


def source_id(seed):
    return 8000+seed%100+2*(seed in GROUPS['fresh'])


def permute(seed):
    rng = Random(f'margin-{seed}')
    while True:
        donor = rng.sample(N,8)
        if all(donor[j]!=j for j in N):
            return donor


def assess(node):
    """A repeated pattern adds equal loss to all functions and cancels in the gap."""
    bank = node.bank
    leader = bank.cells[bank.lead]
    fits = sorted(leader.costs)
    order = sorted(range(24),key=node.counts.__getitem__,reverse=True)
    gap = fits[1]-fits[0]
    lead = node.counts[order[1]]-node.counts[order[2]]
    matches = set(base.PAIRS[bank.lead])==set(order[:2])
    coverage = leader.cover==15 and None not in leader.table and leader.seen>=32
    return dict(costs=fits[:2],gap=gap,lead=lead,top=order[:3],matches=matches,coverage=coverage,
                ready=coverage and matches and gap>=4 and lead>=4)


def train(initial,top,mapping,stream,schedule=None):
    """A completed run supplies only eight times to the Yoked control."""
    assert not c85.Resident.live
    c85.Resident.peak = 0
    start = process_time()
    logs = [dict(trace=[],blocks=[]) for _ in N]
    rec = dict(logs=logs,sent=[],upper=[],reports=[],broadcast=[],toggles=[],accepted=[],stops=[None]*8)
    edges = c83.graph(top,mapping)
    offsets = [0]*8
    previous = None
    held = {}
    snapshots = []
    updates = active = created = support = sorts = tests = 0
    for t,(x,noise,correctness,direct) in enumerate(stream,1):
        assert direct is None
        if t==1:
            nodes = {j:c85.TransitionNode(slots,x) for j,slots in enumerate(initial)}
        active += len(nodes)
        sent = []
        for j in N:
            if j in nodes:
                vote,entry = nodes[j].predict(x)
                logs[j]['trace'].append(entry)
            else:
                vote = c80.forecast(held[j],x)
            sent.append(vote^offsets[j])
        upper = c81.predict_upper(top,mapping,sent,noise)
        failures = correctness(upper)
        answers = [u^v for u,v in zip(upper,failures,strict=True)]
        if previous is None:
            rec['rounds'] = c84.propagate(edges,mapping,answers)
            offsets = [q[1] for q in rec['rounds'][-1]]
            signal = answers
        else:
            signal = [answers[j]^previous[j] for j in N]
        previous = answers
        for key,v in zip(('sent','upper','reports','broadcast'),
                         (sent,upper,[1-v for v in failures],signal),strict=True):
            rec[key].append(base.bits(v))
        toggles = ['.']*8
        accepted = ['.']*8
        for j in list(nodes):
            (a,_),(b,_) = edges[j]
            toggle = signal[a]&signal[b] if t>1 else 0
            use = int(t==1 or signal[a]==signal[b])
            toggles[j],accepted[j] = str(toggle),str(use)
            updates += 2*use
            c87.learn(nodes[j],x,toggle,use)
            if t%128:
                continue
            node = nodes[j]
            bank = node.bank
            test = assess(node) if schedule is None else None
            tests += int(test is not None)
            freeze = t<LENGTH and (test['ready'] if test else t==schedule[j])
            block = dict(state=bank.state(),digest=bank.digest(),seen=bank.cells[bank.lead].seen,
                         test=test,revision=None)
            logs[j]['blocks'].append(block)
            if freeze:
                rec['stops'][j] = t
                held[j] = block['state'][:2]
                created += bank.created
                del nodes[j]
            elif t<LENGTH:
                block['revision'] = node.revise(t)
                sorts += 1
                support += t>128
            del node,bank
        rec['toggles'].append(''.join(toggles))
        rec['accepted'].append(''.join(accepted))
        if not t%128:
            assert c85.Resident.live==6*len(nodes)
            snapshots.append(c85.footprint((nodes,held,offsets,previous,edges,schedule)))
    elapsed = process_time()-start
    assert t==LENGTH and c85.Resident.peak==48
    created += sum(q.bank.created for q in nodes.values())
    rec['costs'] = dict(lower=2*active,upper=t*8,observations=active*24,sorts=sorts,readiness=tests,
        support=support,peak=c85.Resident.peak,created=created,extra_previous=updates,
        initial_patterns=created,delta_tests=updates*5,reports=t*8,broadcasts=active*2,
        packets=32,packet_bits=32*6,closure=16)
    return rec,dict(seconds=elapsed,bytes=snapshots)


def contacts(k,xs,steps,allowed,toggles,j):
    """Reconstruct the leader's evidence offline, separately checking the informative gap."""
    if k not in steps:
        return None
    votes = c85.Differences(base.patch(xs[0],k))
    informative = c85.Differences(votes.origin)
    for i in steps[k]:
        if allowed[i][j]!='1':
            continue
        a,b = base.patch(xs[max(0,i-1)],k),base.patch(xs[i],k)
        votes.teach(a,b,int(toggles[i][j]))
        if a!=b:
            informative.teach(a,b,int(toggles[i][j]))
    assert len(set(v-u for v,u in zip(votes.costs,informative.costs,strict=True)))==1
    return dict(seen=votes.seen,table=votes.entries(),changed=informative.seen,
                errors=min(votes.costs),informative_errors=min(informative.costs))


def diagnose(rec,spec,practice,j):
    """The hidden layout and counterfactual target pair never reach the learner."""
    xs = [q[0] for q in practice]
    first = practice[0][2][j]
    target = tuple(sorted((spec['layout'][j],spec['layout'][(j+1)%8])))
    goal = c84.RULES[first^spec['signs'][j]]
    log = rec['logs'][j]
    stop = rec.get('stops',[None]*8)[j]
    links = spec['initial'][j]
    steps = {}
    history = []
    for i,b in enumerate(log['blocks']):
        ids = {base.INDEX[k] for k in combinations(links,2)}
        steps = {k:steps.get(k,[]) for k in ids}
        for t in range(128*i,128*(i+1)):
            for k in log['trace'][t][0]:
                steps[k].append(t)
        q = b['state']
        history.append(dict(pair=list(base.PAIRS[q[0]]),table=q[1],seen=b['seen'],
            exact=c84.status(q,spec,j)==first,present=base.INDEX[target] in steps,test=b.get('test')))
        if b['revision']:
            links = b['revision']['links']
    def history_for(k):
        return contacts(k,xs,steps,rec['accepted'],rec['toggles'],j)
    leader = history_for(q[0])
    wanted = history_for(base.INDEX[target])
    assert leader['table']==q[1] and leader['seen']==b['seen']
    if b.get('test'):
        assert b['test']['costs'][0]==leader['errors']
    end = history[-1]
    return dict(target=list(target),goal=goal,blocks=history,stop=stop,
        bad=stop is not None and not end['exact'],missing='.' in end['table'],
        updates=sum(row[j]=='1' for row in rec['accepted']),leader=leader,intended=wanted)


def evaluate(rec,spec,practice,tests,arm):
    cells = [diagnose(rec,spec,practice,j) for j in N]
    live = [s.count('0') for s in rec['reports']]
    live = [sum(live[t:t+128]) for t in range(0,LENGTH,128)]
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
    exposure = sum(q['stop'] or LENGTH for q in cells)
    costs = dict(rec['costs'],active=exposure,frozen=8192-exposure,
                 margin_sorts=rec['costs']['readiness'] if arm=='Margin' else 0)
    assert costs['lower']==2*exposure and costs['extra_previous']==2*sum(q['updates'] for q in cells)
    return dict(cells=cells,blocks=live,costs=costs,frozen=frozen)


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
                   rules=f['exact'],paths=sum(f['paths']),live=sum(v['blocks']),late=late,test=f['test'],
                   bad=sum(c['bad'] for c in v['cells']),stopped=sum(c['stop'] is not None for c in v['cells']),
                   saved=v['costs']['frozen'])
            checks[seed] = values
        groups = {}
        for group,seeds in GROUPS.items():
            rows = [checks[str(s)] for s in seeds]
            def total(arm,key):
                return sum(row[arm][key] for row in rows)
            intact = all(r['Never']['rules']<=r['Margin']['rules'] and r['Never']['paths']<=r['Margin']['paths']
                         and r['Never']['test']>=r['Margin']['test'] for r in rows)
            safe = (not total('Margin','bad') and intact and total('Margin','saved')>=2048*len(rows)
                    and total('Margin','stopped')>=4*len(rows))
            timing = (total('Margin','bad')<total('Yoked','bad') and total('Margin','test')<total('Yoked','test')
                      and total('Margin','live')<=total('Yoked','live'))
            groups[group] = dict(safe=safe,timing=timing)
        report[k] = dict(checks=checks,groups=groups,safe=all(q['safe'] for q in groups.values()),
                         timing=all(q['timing'] for q in groups.values()))
    return report


def run(seed,prior,reference):
    base_run = prior['records']['Ready']
    mapping = prior['mapping']
    top = [o['blocks'][-1]['state'] for o in base_run['logs'][8:]]
    assert all(c80.exact(top[j],mapping,j,2) for j in N)
    source = c84.problem(seed,prior)[1]
    spec,walks,probes = c85.problem(seed,prior,dict(stream=source))
    spec.update(base=source_id(seed),donor=permute(seed),prior=base_run['costs'],mapping=mapping,top=top,stats={})
    def encode(batch):
        return [base.bits(x+extra) for x,extra,_,_ in batch]
    evidence = dict(stream=source,probes=encode(probes),walks={})
    cpu = {}
    for count,practice in walks.items():
        k = str(count)
        records,times = {},{}
        for arm in ARMS:
            args = spec['initial'],top,mapping,c81.live(practice,False)
            if arm=='Never':
                rec,times[arm] = c87.train(*args,'Agree')
            else:
                schedule = None if arm=='Margin' else [records['Margin']['stops'][i] for i in spec['donor']]
                rec,times[arm] = train(*args,schedule)
            records[arm] = rec
            if 'components' not in spec:
                roots = [p[0] for p in rec['rounds'][-1]]
                spec['components'] = [[j for j in N if roots[j]==r] for r in sorted(set(roots))]
                spec['rounds'] = rec['rounds']
            assert rec['rounds']==spec['rounds']
            assert rec['broadcast']==records['Never']['broadcast']
        assert records['Margin']['costs']['lower']==records['Yoked']['costs']['lower']
        spec['stats'][k] = {a:evaluate(records[a],spec,practice,probes,a) for a in ARMS}
        cpu[k] = times
        evidence['walks'][k] = dict(rows=encode(practice),records=records)
        if reference is not None:
            assert reference['probes']==evidence['probes']
            assert reference['walks'][k]['rows']==evidence['walks'][k]['rows']
            assert records['Never']==reference['walks'][k]['records']['Agree']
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
        runs = pool.map(run,SEEDS,[archive[str(source_id(s))] for s in SEEDS],[history.get(str(s)) for s in SEEDS])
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
        print(k,row['groups'])


if __name__=='__main__':
    main()

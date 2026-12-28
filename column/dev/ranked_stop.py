"""C92. Allow an already retained alternative to earn release on its own evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import margin_stop as c89
from margin_stop import c87,c85,c84,base,c80,c81,c83,N,LENGTH,FLIPS

ARMS = ('Margin','Ranked')
GROUPS = dict(replay=c89.SEEDS,fresh=(9201,9202,9203,9204))
SEEDS = GROUPS['replay']+GROUPS['fresh']
PINS = dict(summary='fcc7435edbacfca4d782495e027b4a6ae8ece4e81c06667cd83a6a45382f3a1e',
            evidence='99cdf8f718e2b6e649db85bc22df9928d5082503eab267da6d7b4ab1e3113d66')


def pinned(folder):
    for key,pin in PINS.items():
        blob = (folder/(key+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==pin
        if key=='evidence':
            records = json.loads(blob)
    return records


def candidate(node):
    """Read existing evidence only. A missing pair cannot take the slot."""
    top = sorted(range(24),key=node.counts.__getitem__,reverse=True)[:3]
    lead = node.counts[top[1]]-node.counts[top[2]]
    k = base.INDEX[tuple(sorted(top[:2]))]
    cell = node.bank.cells.get(k)
    summary = dict(top=top,lead=lead,present=cell is not None,ready=False)
    if cell is None:
        return summary
    best = sorted(cell.costs)[:2]
    coverage = cell.seen>=32 and cell.cover==15 and None not in cell.table
    gap = best[1]-best[0]
    summary.update(costs=best,seen=cell.seen,gap=gap,coverage=coverage,
                   state=[k,cell.entries(),bool(cell.retired),0],ready=coverage and lead>=4 and gap>=4)
    return summary


def train(initial,top,mapping,stream):
    """Match C89 practice until the retained top pair earns release."""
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
    updates = active = created = support = sorts = tests = present = 0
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
            ranked = candidate(node)
            tests += 1
            present += ranked['present']
            freeze = t<LENGTH and ranked['ready']
            initial_leader = bank.state()
            block = dict(state=initial_leader,digest=bank.digest(),seen=bank.cells[bank.lead].seen,
                         test=None,revision=None,original=initial_leader,candidate=ranked)
            if freeze:
                block.update(test=ranked,state=ranked['state'],seen=ranked['seen'])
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
            snapshots.append(c85.footprint((nodes,held,offsets,previous,edges,None)))
    elapsed = process_time()-start
    assert t==LENGTH and c85.Resident.peak==48
    created += sum(q.bank.created for q in nodes.values())
    rec['costs'] = dict(lower=2*active,upper=t*8,observations=active*24,sorts=sorts,readiness=tests,
        support=support,peak=c85.Resident.peak,created=created,extra_previous=updates,
        initial_patterns=created,delta_tests=updates*5,reports=t*8,broadcasts=active*2,
        packets=32,packet_bits=32*6,closure=16,lookups=tests,fit_sorts=present)
    return rec,dict(seconds=elapsed,bytes=snapshots)


def compare(records,stats,tests):
    left,right = (records[a] for a in ARMS)
    assert left['broadcast']==right['broadcast'] and left['rounds']==right['rounds']
    events = []
    for j in N:
        a,b = [r['logs'][j] for r in (left,right)]
        end = right['stops'][j] or LENGTH
        assert end<=(left['stops'][j] or LENGTH)
        assert b['trace']==a['trace'][:end] and len(b['trace'])==end
        for i,block in enumerate(b['blocks']):
            matched = a['blocks'][i]
            assert block['original']==matched['state'] and block['digest']==matched['digest']
            if block['revision']:
                assert block['revision']==matched['revision']
            if block['candidate']['present']:
                cand = block['candidate']
                if cand['state'][0]==block['original'][0]:
                    assert all(cand[q]==matched['test'][q] for q in ('costs','gap','coverage','lead','ready'))
        old,new = [stats[name]['cells'][j] for name in ARMS]
        before = old['blocks'][end//128-1]
        eventual = old['blocks'][-1]
        result = new['blocks'][-1]
        change = before['pair']!=result['pair']
        assert not change or new['stop']
        if not change:
            assert old['stop']==new['stop'] and eventual['table']==result['table']
        events.append(dict(override=change,immediate=int(result['exact'])-int(before['exact']),
                           lasting=int(result['exact'])-int(eventual['exact']),
                           saved=(old['stop'] or LENGTH)-end))
    live = dict(fixed=0,lost=0)
    for a,b in zip(left['reports'],right['reports'],strict=True):
        for u,v in zip(a,b,strict=True):
            live['fixed'] += u<v
            live['lost'] += u>v
    frozen = dict(fixed=0,lost=0)
    for a,b,(_,_,_,z) in zip(left['swaps']['normal'],right['swaps']['normal'],tests[:512],strict=True):
        for j in N:
            frozen['fixed'] += int(a[j])!=z[j] and int(b[j])==z[j]
            frozen['lost'] += int(a[j])==z[j] and int(b[j])!=z[j]
    return dict(events=events,live=live,frozen=frozen)


def score(arm,rec,spec,practice,tests):
    # Same frozen scoring, with Ranked's released state replacing the leader on the last block.
    item = c89.evaluate(rec,spec,practice,tests,'Margin')
    costs = item['costs']
    if arm=='Margin':
        costs.update(lookups=0,fit_sorts=costs['readiness'])
    else:
        for cell,log in zip(item['cells'],rec['logs'],strict=True):
            for outcome,block in zip(cell['blocks'],log['blocks'],strict=True):
                outcome['candidate'] = block['candidate']
    return item


def judge(layouts):
    decisions = {}
    for k in map(str,FLIPS):
        checks = {}
        for seed,spec in layouts.items():
            stats = spec['stats'][k]
            impact = stats['impact']
            events = impact['events']
            a,b = [stats[name] for name in ARMS]
            current = {}
            for name in ARMS:
                item = stats[name]
                f,z = item['frozen'],item['frozen']['swaps']
                ok = (f['exact']>=7 and sum(f['paths'])>=6 and max(f['lower'],f['test'])*10<=4096 and
                      z['conflicts']>=1800 and 5*z['joint']>=4*z['conflicts'] and 10*z['noise_flips']<=4096)
                current[name] = dict(transfer=ok,useful=ok and 5*sum(item['blocks'][6:])<=2048)
            safe = (not any(c['bad'] for c in b['cells']) and
                    all(e['immediate']>=0 and e['lasting']>=0 for e in events)
                    and b['frozen']['test']<=a['frozen']['test'])
            checks[seed] = dict(current,safe=safe,upgrades=sum(e['lasting']>0 for e in events),
                preserved=b['frozen']['exact']>=a['frozen']['exact'] and sum(b['frozen']['paths'])>=sum(a['frozen']['paths']),
                gain=a['frozen']['test']-b['frozen']['test'],live=sum(a['blocks'])-sum(b['blocks']),
                saved=a['costs']['active']-b['costs']['active'])
        groups = {}
        for group,ids in GROUPS.items():
            rows = [checks[str(i)] for i in ids]
            safe = all(r['safe'] for r in rows)
            benefit = (safe and all(r['preserved'] for r in rows) and sum(r['upgrades'] for r in rows)>0
                       and sum(r['gain'] for r in rows)>0 and min(sum(r[q] for r in rows) for q in ('live','saved'))>=0)
            groups[group] = dict(safe=safe,benefit=benefit)
        decisions[k] = dict(checks=checks,groups=groups,safe=all(q['safe'] for q in groups.values()),
                            benefit=all(q['benefit'] for q in groups.values()))
    return decisions


def run(seed,prior,reference):
    base_run = prior['records']['Ready']
    mapping = prior['mapping']
    top = [o['blocks'][-1]['state'] for o in base_run['logs'][8:]]
    assert all(c80.exact(top[j],mapping,j,2) for j in N)
    source = c84.problem(seed,prior)[1]
    spec,walks,probes = c85.problem(seed,prior,dict(stream=source))
    spec.update(base=c89.source_id(seed),prior=base_run['costs'],mapping=mapping,top=top,stats={})
    def encode(batch):
        return [base.bits(x+extra) for x,extra,_,_ in batch]
    evidence = dict(stream=source,probes=encode(probes),walks={})
    cpu = {}
    for count,practice in walks.items():
        k = str(count)
        records,times = {},{}
        for arm in ARMS:
            args = spec['initial'],top,mapping,c81.live(practice,False)
            rec,times[arm] = c89.train(*args) if arm=='Margin' else train(*args)
            records[arm] = rec
            if 'components' not in spec:
                roots = [p[0] for p in rec['rounds'][-1]]
                spec['components'] = [[j for j in N if roots[j]==r] for r in sorted(set(roots))]
                spec['rounds'] = rec['rounds']
            assert rec['rounds']==spec['rounds']
        stats = {a:score(a,records[a],spec,practice,probes) for a in ARMS}
        stats['impact'] = compare(records,stats,probes)
        spec['stats'][k] = stats
        cpu[k] = times
        evidence['walks'][k] = dict(rows=encode(practice),records=records)
        if reference is not None:
            assert reference['probes']==evidence['probes']
            assert reference['walks'][k]['rows']==evidence['walks'][k]['rows']
            assert records['Margin']==reference['walks'][k]['records']['Margin']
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
        runs = pool.map(run,SEEDS,[archive[str(c89.source_id(s))] for s in SEEDS],[history.get(str(s)) for s in SEEDS])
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

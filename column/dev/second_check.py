"""C95. Keep the leader but redirect the second check after a strong sender ranking."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import ranked_stop as c92
from ranked_stop import c89, c87,c85,c84,base,c80,c81,c83,N,LENGTH,FLIPS

ARMS = ('Ranked','Target','Lottery')
GROUPS = dict(replay=c92.SEEDS,fresh=tuple(range(9501,9517)))
SEEDS = GROUPS['replay']+GROUPS['fresh']
PINS = dict(summary='ceed3d1f1caf1c6f2346eee107b2143bc2bb55acf93601aa7984d404ada93ab7',
            evidence='27ee42e9505a1ef4900f7c108a0048f7fea20c995eb66b6a574308cef1e3bef3')


def pinned(folder):
    for key,pin in PINS.items():
        blob = (folder/(key+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==pin
        if key=='evidence':
            records = json.loads(blob)
    return records


def parent(seed):
    return 8001+(seed-9501)%4 if seed in GROUPS['fresh'] else c89.source_id(seed)


class SecondBank(c85.TransitionBank):
    """Keep one preference for this block. Never evaluate a third pair."""
    preferred = None

    def choose(self,width):
        leader,ordinary = super().choose(width)
        self.ordinary = ordinary
        if self.preferred is None or self.preferred==leader:
            return [leader,ordinary]
        return [leader,self.preferred]

    def assign(self,arm,ranked,key):
        self.preferred = None
        if ranked['lead']>=4:
            assert not ranked['ready']
            best = base.INDEX[tuple(sorted(ranked['top'][:2]))]
            assert best in self.cells and len(self.cells)==6
            if arm=='Lottery':
                self.preferred = Random(key).choice(list(self.cells))
            else:
                assert arm=='Target'
                self.preferred = best
        return self.preferred


class Node(c85.TransitionNode):
    def __init__(self,slots,x):
        self.bank = SecondBank(slots,x)
        self.counts = [0]*24
        self.previous = x


def train(initial,top,mapping,stream,arm,seed,count):
    """C92 practice. Set a preference only after each unsuccessful stop and revision."""
    assert not c85.Resident.live
    c85.Resident.peak = 0
    start = process_time()
    logs = [dict(trace=[],blocks=[],ordinary=[]) for _ in N]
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
            nodes = {j:Node(slots,x) for j,slots in enumerate(initial)}
        active += len(nodes)
        sent = []
        for j in N:
            if j in nodes:
                vote,entry = nodes[j].predict(x)
                logs[j]['trace'].append(entry)
                logs[j]['ordinary'].append(nodes[j].bank.ordinary)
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
            ranked = c92.candidate(node)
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
                block['next'] = bank.assign(arm,ranked,f'second-{seed}-{count}-{j}-{t}')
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


def account(arm,rec,stats,ref):
    """Offline only. Count local displacements and net exposure at identical budgets."""
    for j,cell in enumerate(stats[arm]['cells']):
        wanted = base.INDEX[tuple(cell['target'])]
        log = rec['logs'][j]
        trace = log['trace']
        original = ref['logs'][j]['trace']
        end = min(len(stats[a]['cells'][j]['blocks']) for a in ARMS)*128
        totals = dict(end=end,accepted=0,checks=0,used=0,added=0,removed=0,new_used=0,missed=0,
                      exact=cell['blocks'][end//128-1]['exact'])
        cell['shared'] = totals
        for i,block in enumerate(cell['blocks']):
            designated = log['blocks'][i-1]['next'] if i and arm!='Ranked' else None
            practice = dict(preferred=None if designated is None else list(base.PAIRS[designated]),
                accepted=0,checks=0,used=0,redirect=0,changed=0,helped=0,hurt=0,stolen=0)
            for t in range(128*i,128*i+128):
                pair = trace[t][0]
                assert len(set(pair))==len(pair)==2
                valid = rec['accepted'][t][j]=='1'
                hit = wanted in pair
                practice['accepted'] += valid
                practice['checks'] += hit
                practice['used'] += hit and valid
                if arm!='Ranked' and pair[1]!=log['ordinary'][t]:
                    assert pair[1]==designated
                    practice['redirect'] += 1
                    practice['changed'] += valid
                    practice['helped'] += valid and pair[1]==wanted
                    practice['hurt'] += valid and log['ordinary'][t]==wanted
                    practice['stolen'] += log['ordinary'][t]==wanted
                if t<end:
                    assert rec['accepted'][t][j]==ref['accepted'][t][j]
                    before = wanted in original[t][0]
                    totals['accepted'] += valid
                    totals['checks'] += hit
                    totals['used'] += hit and valid
                    totals['added'] += hit and not before
                    totals['removed'] += before and not hit
                    totals['new_used'] += hit and valid and not before
                    totals['missed'] += before and valid and not hit
            block['practice'] = practice
    c = stats[arm]['costs']
    details = [b['practice'] for v in stats[arm]['cells'] for b in v['blocks']]
    assignments = sum(v['preferred'] is not None for v in details)
    c.update(assignments=assignments,draws=assignments if arm=='Lottery' else 0,
             comparisons=0 if arm=='Ranked' else c['active'])
    assert 2*sum(v['accepted'] for v in details)==c['extra_previous']


def compare(records,stats,tests):
    ref = records['Ranked']
    for arm in ARMS:
        assert ref['broadcast']==records[arm]['broadcast'] and ref['rounds']==records[arm]['rounds']
        account(arm,records[arm],stats,ref)
    effects = {}
    for name in ARMS[1:]:
        rec = records[name]
        live = dict(fixed=0,lost=0)
        for a,b in zip(ref['reports'],rec['reports'],strict=True):
            for u,v in zip(a,b,strict=True):
                live['fixed'] += u<v
                live['lost'] += u>v
        frozen = dict(fixed=0,lost=0)
        for a,b,(_,_,_,z) in zip(ref['swaps']['normal'],rec['swaps']['normal'],tests[:512],strict=True):
            for j in N:
                frozen['fixed'] += int(a[j])!=z[j] and int(b[j])==z[j]
                frozen['lost'] += int(a[j])==z[j] and int(b[j])!=z[j]
        effects[name] = dict(live=live,frozen=frozen)
    return effects


def decision(data):
    checks = {}
    for seed,stats in data.items():
        current = {}
        for name in ARMS:
            item = stats[name]
            f = item['frozen']
            z = f['swaps']
            ok = (f['exact']>=7 and sum(f['paths'])>=6 and max(f['lower'],f['test'])*10<=4096 and
                  z['conflicts']>=1800 and 5*z['joint']>=4*z['conflicts'] and 10*z['noise_flips']<=4096)
            current[name] = dict(transfer=ok,useful=ok and 5*sum(item['blocks'][6:])<=2048,
              prefix=sum(c['shared']['exact'] for c in item['cells']))
        a,b = [stats[name] for name in ARMS[:2]]
        losses = sum(x['blocks'][-1]['exact'] and not y['blocks'][-1]['exact']
                     for x,y in zip(a['cells'],b['cells'],strict=True))
        gain = a['frozen']['test']-b['frozen']['test']
        safe = (not any(c['bad'] for c in b['cells']) and losses==0 and gain>=0
                and a['frozen']['exact']<=b['frozen']['exact']
                and sum(a['frozen']['paths'])<=sum(b['frozen']['paths']))
        checks[seed] = dict(current,safe=safe,gain=gain,live=sum(a['blocks'])-sum(b['blocks']),
            saved=a['costs']['active']-b['costs']['active'],control=stats['Lottery']['frozen']['test']-b['frozen']['test'])
    groups = {}
    for group,ids in GROUPS.items():
        rows = [checks[str(seed)] for seed in ids]
        prefix = {name:sum(r[name]['prefix'] for r in rows) for name in ARMS}
        safe = all(r['safe'] for r in rows)
        benefit = (safe and sum(r['gain']>0 for r in rows)>=2 and 100*sum(r['gain'] for r in rows)>=4096*len(rows)
                   and sum(r['control'] for r in rows)>0 and prefix['Target']>max(prefix['Lottery'],prefix['Ranked'])
                   and min(sum(r[q] for r in rows) for q in ('live','saved'))>=0)
        groups[group] = dict(safe=safe,benefit=benefit)
    return dict(checks=checks,groups=groups,safe=all(q['safe'] for q in groups.values()),
                benefit=all(q['benefit'] for q in groups.values()))


def judge(layouts):
    return {k:decision({s:l['stats'][k] for s,l in layouts.items()}) for k in map(str,FLIPS)}


def run(seed,prior,reference):
    base_run = prior['records']['Ready']
    mapping = prior['mapping']
    top = [o['blocks'][-1]['state'] for o in base_run['logs'][8:]]
    assert all(c80.exact(top[j],mapping,j,2) for j in N)
    source = c84.problem(seed,prior)[1]
    spec,walks,probes = c85.problem(seed,prior,dict(stream=source))
    spec.update(base=parent(seed),prior=base_run['costs'],mapping=mapping,top=top,stats={})
    def encode(batch):
        return [base.bits(x+extra) for x,extra,_,_ in batch]
    evidence = dict(stream=source,probes=encode(probes),walks={})
    cpu = {}
    for count,practice in walks.items():
        k = str(count)
        records,times = {},{}
        for arm in ARMS:
            args = spec['initial'],top,mapping,c81.live(practice,False)
            rec,times[arm] = c92.train(*args) if arm=='Ranked' else train(*args,arm,seed,count)
            records[arm] = rec
            if 'components' not in spec:
                roots = [p[0] for p in rec['rounds'][-1]]
                spec['components'] = [[j for j in N if roots[j]==r] for r in sorted(set(roots))]
                spec['rounds'] = rec['rounds']
            assert rec['rounds']==spec['rounds']
        stats = {a:c92.score('Ranked',records[a],spec,practice,probes) for a in ARMS}
        stats['impact'] = compare(records,stats,probes)
        spec['stats'][k] = stats
        cpu[k] = times
        evidence['walks'][k] = dict(rows=encode(practice),records=records)
        if reference is not None:
            assert reference['probes']==evidence['probes']
            assert reference['walks'][k]['rows']==evidence['walks'][k]['rows']
            assert records['Ranked']==reference['walks'][k]['records']['Ranked']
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
        runs = pool.map(run,SEEDS,[archive[str(parent(s))] for s in SEEDS],[history.get(str(s)) for s in SEEDS])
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

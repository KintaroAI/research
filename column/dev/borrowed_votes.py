"""C73. Match saved evidence while changing which rule supplies its signs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from time import process_time

import pair_recall as parent
from pair_recall import base,core,four,prior,TASKS,state_at

ARMS = ('Reset','Probe','Addresses','Borrow','Blind','Recall')
BLOCKS = dict(earlier=parent.BLOCKS['earlier']+parent.BLOCKS['fresh'],fresh=(7301,7302))
PINS = {'summary':'2af4bc03b894a3f4e6778bacbb488fe3d7f254459c7995e511aaf003fa1f33ec',
        'evidence':'445b27e200a6a2d786281587e860379bf6cbf247be655bfd9c30c4073d8d1c93'}


def signs(seed):
    rows = [list(q) for q in product((0,1),repeat=3)]
    Random(f'operators-{seed}').shuffle(rows)
    return rows


def relabel(rows,assignment,phase):
    return [(x,[v^q[phase] for v,q in zip(y,assignment,strict=True)]) for x,y in rows]


def examples(seed,layout,task,assignment):
    rows = parent.stream(seed,layout,task)
    return (relabel(rows[:384],assignment,0)+relabel(rows[384:1024],assignment,1)
            +relabel(rows[1024:],assignment,TASKS[task]))


def replace_signs(cell,table):
    """Use only the signs of the leader before the second failure."""
    for k,bit in enumerate(map(int,table)):
        if cell.table[k]!=bit:
            cell.counts[k].reverse()
            cell.table[k] = bit


class Receiver(parent.Receiver):
    def __init__(self,arm):
        super().__init__('Recall' if arm in ('Blind','Borrow') else arm)
        self.policy = arm
        self.second_table = None
        self.log['restored'] = None

    def reinstate(self):
        if self.policy=='Borrow':
            replace_signs(self.parent,self.second_table)
        super().reinstate()
        cell = self.cells[self.log['first']['leader']]
        self.log['restored'] = dict(counts=[h[:] for h in cell.counts],seen=cell.seen,
                                    table=cell.entries(),reserve=cell.balance,demoted=bool(cell.retired))

    def step(self,x,answer,t,sorter,total):
        previous = self.parent
        entry = super().step(x,answer,t,sorter,total)
        event = self.log
        if self.policy=='Borrow' and event['second'] and event['second']['scene']==t:
            # The live, pre-feedback ballot is recorded with the original call.
            self.second_table = entry[1]
        if len(event['checks'])==4 and event['checks'][-1][0]==t:
            if self.policy=='Blind' and not event['accepted']:
                self.parent = previous
                self.reinstate()
                self.parent = None
            self.second_table = None
        return entry


def train(arm,rows):
    assert arm in ARMS and len(rows)==1536
    nets = [Receiver(arm) for _ in range(8)]
    sorters = [base.Sorter() for _ in nets]
    trace,stages,decisions = [[] for _ in nets],{},{}
    elapsed = 0.
    counts = 0
    for start in range(0,len(rows),128):
        begin = process_time()
        for t,(x,y) in enumerate(rows[start:start+128],start+1):
            activity = sum(x) if sorters else None
            counts += len(sorters)*len(x)
            for j,net in enumerate(nets):
                trace[j].append(net.step(x,y[j],t,sorters[j] if sorters else None,activity))
        elapsed += process_time()-begin
        before = core.observe(nets)
        if t==1536:
            break
        begin = process_time()
        scores = [s.order() for s in sorters]
        if t==128:
            links = four.select('Adjusted',{},scores)
        else:
            plans = [prior.reserve(n,s['Adjusted'],'Support') for n,s in zip(nets,scores,strict=True)]
            decisions[str(t)] = [p[1] for p in plans]
            links = [p[0] for p in plans]
        for net,keep in zip(nets,links,strict=True):
            net.reopen(keep)
        if t==1408:
            sorters.clear()
        elapsed += process_time()-begin
        assert all(len(n.cells)==6 for n in nets)
        stages[str(t)] = dict(before=before,after=core.observe(nets),scores=scores,links=links,
                              pairs=6,sender_bins=192 if sorters else 0)
    budget = dict(peak=276,calls=sum(len(h[0]) for log in trace for h in log),
                  counts=counts,sorts=len(stages)*8,scans=sum(n.scans for n in nets),
                  cleared_bins=sum(n.cleared for n in nets),checks=sum(len(n.log['checks']) for n in nets),
                  copies=sum(n.log['first'] is not None and arm!='Reset' for n in nets),
                  installed=sum(n.log['installed'] is not None for n in nets))
    return dict(trace=trace,stages=stages,decisions=decisions,end=before,
                events=[n.log for n in nets],budget=budget),elapsed


def evaluate(rec,rows,probe,layout,task,assignment):
    live = [[base.answers(x,y[j],[ids[0],*other]) for (x,y),(ids,*other)
             in zip(rows,log,strict=True)] for j,log in enumerate(rec['trace'])]
    def part(a,b):
        return [v for h in live for v in h[a:b]]
    def freeze(leaders,data):
        return [[base.answers(x,y[j],leader) for x,y in data] for j,leader in enumerate(leaders)]
    tests = [probe,prior.shift(probe),prior.shift(prior.shift(probe))]
    tests = [relabel(batch,assignment,i) for i,batch in enumerate(tests)]
    selected = tests[TASKS[task]]
    frozen = {'B-before':freeze(rec['stages']['1024']['before']['leaders'],tests[1])}
    for t in (1024,1032,1056,1152,1280,1408,1536):
        frozen[str(t)] = freeze([state_at(rec,j,t) for j in range(8)],selected)
    for k,data in zip('ABC',tests,strict=True):
        frozen[k] = freeze(rec['end']['leaders'],data)
    details = []
    for j,h in enumerate(live):
        def target(offset):
            return base.INDEX[tuple(sorted((layout[(j+offset)%8],layout[(j+offset+1)%8])))]
        event = rec['events'][j]
        truth = ['1001' if bit else '0110' for bit in assignment[j]]
        wanted = [target(TASKS[task]),truth[TASKS[task]]]
        seq = [state_at(rec,j,t)[:2] for t in range(1024,1537)]
        stable = 1+max((i for i,v in enumerate(seq) if v!=wanted),default=-1)
        start = event['checks'][-1][0]-1024 if event['installed'] is not None else len(seq)
        archived = event['first']['leader'] if event['first'] else None
        post = [v for v in seq[max(0,start):-1] if v[0]==archived]
        details.append(dict(errors=[sum(v[0] for v in h[1024:1024+n]) for n in (8,32,128,512)],
            frozen={k:sum(x[0] for x in q[j]) for k,q in frozen.items()},
            first=seq.index(wanted) if wanted in seq else None,stable=stable if stable<=512 else None,
            exact=seq[-1]==wanted,ready=archived==target(0) and seq[0]==[target(1),truth[1]],
            uses_A=seq[:-1].count([target(0),truth[0]]),uses_B=seq[:-1].count([target(1),truth[1]]),
            reentered=len(post),restored=sum(v[1]==truth[0] for v in post)))
    scores = dict(lifetime=base.totals(part(0,1536)),prefix=base.totals(part(384,1024)),
                  live={str(n):base.totals(part(1024,1024+n)) for n in (8,32,128,512)},
                  frozen={k:base.totals([x for h in v for x in h]) for k,v in frozen.items()},
                  receivers=details)
    return scores,dict(early=part(1024,1056),late=part(1024,1536),final=[v for h in frozen['1536'] for v in h])


def trial(spec):
    seed,task = spec
    layout = four.setup(seed)['layout']
    assignment = signs(seed)
    rows = examples(seed,layout,task,assignment)
    probe = list(prior.prior.generate(seed,layout,'Fair',(False,False)))
    records,stats,cpu,answers,comparisons = {},{},{},{},{}
    for i,arm in enumerate(ARMS):
        rec,cpu[arm] = train(arm,rows)
        records[arm] = rec
        stats[arm],answers[arm] = evaluate(rec,rows,probe,layout,task,assignment)
        for older in ARMS[:i]:
            a,b = answers[arm],answers[older]
            early = core.compare(dict(a,late=a['early']),dict(b,late=b['early']))
            comparisons[arm+'-'+older] = dict(core.compare(a,b),early=early['late'],early_strict=early['strict'])
        for j,event in enumerate(rec['events']):
            reset = records['Reset']['events'][j]
            assert all(event[k]==reset[k] for k in ('first','second'))
            t = event['second']['scene'] if event['second'] else 1536
            assert rec['trace'][j][:t]==records['Reset']['trace'][j][:t]
            if arm!='Reset':
                probe_rec = records['Probe']
                assert event['checks']==probe_rec['events'][j]['checks']
                assert rec['trace'][j][:t+4]==probe_rec['trace'][j][:t+4]
    print(seed,task,'checked',stats['Recall']['live']['32']['n'],'first 32 errors',
          *(s['live']['32']['errors'] for s in stats.values()),flush=True)
    case = dict(layout=layout,signs=assignment,training=base.encode(rows),test=base.encode(probe),records=records)
    return f'{seed}-{task}',dict(stats=stats,comparisons=comparisons),case,cpu


def decide(scores,evidence):
    blocks = {}
    for name,seeds in BLOCKS.items():
        def same(task,arm,matched_only=False):
            for seed in seeds:
                case = evidence[f'{seed}-{task}']
                a,b = case['records']['Recall'],case['records'][arm]
                for j,(u,v,_) in enumerate(case['signs']):
                    if not matched_only or u==v:
                        if (a['trace'][j]!=b['trace'][j] or a['end']['digests'][j]!=b['end']['digests'][j]):
                            return False
            return True
        def subset(arm):
            return [scores[f'{i}-Return']['stats'][arm]['receivers'][j] for i in seeds
                    for j,(a,b,_) in enumerate(evidence[f'{i}-Return']['signs']) if a!=b]
        def beats(arm):
            a,b = subset('Recall'),subset(arm)
            return (sum(x['errors'][1] for x in a)<sum(x['errors'][1] for x in b) and
                    sum(x['frozen']['1536'] for x in a)<=sum(x['frozen']['1536'] for x in b))
        def difference(task,arm,period):
            comp = [scores[f'{i}-{task}']['comparisons']['Recall-'+arm][period] for i in seeds]
            return sum(x['current']-x['other'] for x in comp)
        def exact(arm):
            return sum(r['exact'] for i in seeds for r in scores[f'{i}-Return']['stats'][arm]['receivers'])
        count = sum(evidence[f'{i}-Return']['records']['Recall']['events'][j]['accepted']
                    for i in seeds for j,(a,b,_) in enumerate(evidence[f'{i}-Return']['signs']) if a!=b)
        transfers = [v for i in seeds for v in evidence[f'{i}-Novel']['records']['Recall']['events']]
        memory = (all(same(k,'Borrow',True) for k in TASKS) and count>0 and
                  beats('Borrow') and beats('Addresses'))
        wins = all(difference('Return',a,p)<0 and exact('Recall')>=exact(a)
                   for a in ('Reset','Probe') for p in ('early','late'))
        reuse = (wins and same('Stay','Reset') and
                 difference('Return','Reset','late')+difference('Novel','Reset','late')<0)
        verdict = (same('Return','Blind') and difference('Novel','Blind','late')<0 and
                   difference('Novel','Blind','final')<=0)
        blocks[name] = dict(memory=memory,reuse=reuse,verdict=verdict,conflicts=count,
                            false=sum(x['accepted'] for x in transfers),
                            decisions=sum(len(x['checks'])==4 for x in transfers))
    decisions = sum(b['decisions'] for b in blocks.values())
    return dict(blocks=blocks,false_ok=decisions>0 and 8*sum(b['false'] for b in blocks.values())<=decisions,
                **{k:all(b[k] for b in blocks.values()) for k in ('memory','reuse','verdict')})


def anchors(folder,scores,cases):
    for key,digest in PINS.items():
        blob = (folder/(key+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==digest
        archive = json.loads(blob)
        for seed,task in product(BLOCKS['earlier'],TASKS):
            name = f'{seed}-{task}'
            item = cases[name]
            j = item['signs'].index([0,0,0])
            for arm in parent.ARMS:
                if key=='summary':
                    assert (scores[name]['stats'][arm]['receivers'][j]==
                            archive['cases'][name]['stats'][arm]['receivers'][j])
                else:
                    past = archive[name]
                    assert past['layout']==item['layout'] and past['test']==item['test']
                    assert all(x[:24]==y[:24] and x[24+j]==y[24+j]
                               for x,y in zip(item['training'],past['training'],strict=True))
                    a,b = item['records'][arm],past['records'][arm]
                    assert a['trace'][j]==b['trace'][j] and a['end']['digests'][j]==b['end']['digests'][j]
                    for k,v in b['events'][j].items():
                        assert a['events'][j][k]==v
                    for t,stage in b['stages'].items():
                        for field in ('links','scores'):
                            assert a['stages'][t][field][j]==stage[field][j]
    for seeds in BLOCKS.values():
        for seed in seeds:
            ref = cases[f'{seed}-Return']
            for task in TASKS:
                item = cases[f'{seed}-{task}']
                assert item['signs']==ref['signs'] and item['test']==ref['test']
                assert item['training'][:1024]==ref['training'][:1024]
                for arm,record in item['records'].items():
                    for j,h in enumerate(record['trace']):
                        assert h[:1025]==ref['records']['Reset']['trace'][j][:1025]
                        if arm in ('Borrow','Addresses'):
                            event = item['records']['Recall']['events'][j]
                            assert record['events'][j]['installed']==event['installed']


def page(scores,cases):
    data = {}
    for name,case in cases.items():
        methods = {}
        for arm,r in case['records'].items():
            methods[arm] = dict(links=[s['links'] for t,s in r['stages'].items() if int(t)>=1024],
                frames=[[[ids[0],vote] for ids,vote,*_ in h[1024:]] for h in r['trace']],
                events=r['events'],stats=scores[name]['stats'][arm])
        data[name] = dict(methods=methods,signs=case['signs'],rows=case['training'][1024:],layout=case['layout'])
    html = Path(__file__).with_suffix('.html.in').read_text()
    return html.replace('__DATA__',base.data(data)).replace('__PAIRS__',base.data(base.PAIRS))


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
    specs = [(s,k) for seeds in BLOCKS.values() for s in seeds for k in TASKS]
    scores,cases,cpu = {},{},{}
    with ProcessPoolExecutor(args.jobs) as pool:
        for name,score,case,cost in pool.map(trial,specs):
            scores[name],cases[name],cpu[name] = score,case,cost
    anchors(args.base,scores,cases)
    summary = dict(cases=scores,decision=decide(scores,cases))
    files = {'summary.json':json.dumps(summary,indent=2,allow_nan=False)+'\n',
             'evidence.json':base.data(cases)+'\n','cpu.json':json.dumps(cpu,indent=2)+'\n',
             'comparison.html':page(scores,cases)}
    args.out.mkdir(parents=True)
    checksums = []
    for name,content in files.items():
        (args.out/name).write_text(content)
        checksums.append(f'{sha256(content.encode()).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(checksums))
    print('Matched C71 XOR controls',summary['decision'])


if __name__=='__main__':
    main()

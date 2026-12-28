"""C75. Preserve the four saved signs with one vote per pattern."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from types import SimpleNamespace

import borrowed_votes as old
from borrowed_votes import base,core,four,prior

TASKS = ('Return','Novel','Complement')
ARMS = ('Addresses','Borrow','BorrowOne','Recall','One')
BLOCKS = dict(earlier=old.BLOCKS['earlier']+old.BLOCKS['fresh'],fresh=(7501,7502,7503,7504))
PINS = {'summary':'1bb23c9cf0b9e4d099bcda493617efd54a65e082714cdf8e2644d8e8758ecca5',
        'evidence':'981fc1b9f0869e7639bfa386d7c7e4eaffa42cc6b5a846be6bfffa5b290caeeb'}


class Receiver(old.Receiver):
    def __init__(self,arm):
        super().__init__({'BorrowOne':'Borrow','One':'Recall'}.get(arm,arm))
        self.minimal = arm in ('One','BorrowOne')

    def step(self,x,answer,t,sorter,total):
        entry = super().step(x,answer,t,sorter,total)
        if self.minimal and self.log['first'] and self.log['first']['scene']==t:
            # Retain just the table between the first alarm and the last check.
            self.parent = SimpleNamespace(table=tuple(self.parent.table))
        return entry

    def reinstate(self):
        if self.minimal:
            table = self.parent.table
            self.parent = base.Local(True)
            for k,bit in enumerate(table):
                self.parent.teach(k,bit)
            assert self.parent.balance==self.parent.seen==4 and self.parent.minimum()==0
        # For BorrowOne apply C73's sign exchange only after all four checks.
        super().reinstate()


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


def trial(spec):
    seed,task = spec
    layout = four.setup(seed)['layout']
    assignment = old.signs(seed)
    probe = list(prior.prior.generate(seed,layout,'Fair',(False,False)))
    branch = 'Return' if task=='Complement' else task
    rows = old.examples(seed,layout,branch,assignment)
    scoring = assignment
    if task=='Complement':
        rows[1024:] = [(x,[1-v for v in y]) for x,y in rows[1024:]]
        # Only post-branch A is complemented in the evaluator.
        scoring = [[1-a,b,c] for a,b,c in assignment]
    arms = ('Recall',) if task=='Complement' else ARMS
    records,stats,cpu,answers,comparisons = {},{},{},{},{}
    for i,arm in enumerate(arms):
        rec,cpu[arm] = train(arm,rows)
        records[arm] = rec
        stats[arm],answers[arm] = old.evaluate(rec,rows,probe,layout,branch,scoring)
        for older in arms[:i]:
            a,b = answers[arm],answers[older]
            early = core.compare(dict(a,late=a['early']),dict(b,late=b['early']))
            comparisons[arm+'-'+older] = dict(core.compare(a,b),early=early['late'],early_strict=early['strict'])
        ref = records[arms[0]]
        for j,event in enumerate(rec['events']):
            assert all(event[k]==ref['events'][j][k] for k in event if k!='restored')
            stop = event['checks'][-1][0] if event['installed'] else 1536
            assert rec['trace'][j][:stop]==ref['trace'][j][:stop]
            if task=='Complement':
                assert not event['accepted'] and all(not hit for _,_,hit in event['checks'])
    print(seed,task,'first 32 errors',*(s['live']['32']['errors'] for s in stats.values()),flush=True)
    case = dict(layout=layout,signs=assignment,training=base.encode(rows),test=base.encode(probe),records=records)
    return f'{seed}-{task}',dict(stats=stats,comparisons=comparisons),case,cpu


def decide(scores,cases):
    blocks = {}
    for name,seeds in BLOCKS.items():
        def events(task):
            return [v for s in seeds for v in cases[f'{s}-{task}']['records']['Recall']['events']]
        def delta(task,a,b,period):
            tag = a+'-'+b
            changes = [scores[f'{s}-{task}']['comparisons'][tag][period] for s in seeds]
            return sum(row['lost']-row['saved'] for row in changes)
        def matching():
            for s in seeds:
                for task in ('Return','Novel'):
                    entry = cases[f'{s}-{task}']
                    a,b = (entry['records'][k] for k in ('BorrowOne','One'))
                    for j,(u,v,_) in enumerate(entry['signs']):
                        if u==v and (a['trace'][j]!=b['trace'][j] or a['end']['digests'][j]!=b['end']['digests'][j]):
                            return False
            return True
        conflict = [(s,j) for s in seeds for j,(a,b,_) in enumerate(cases[f'{s}-Return']['signs']) if a!=b]
        def cost(a,k):
            rows = [scores[f'{s}-Return']['stats'][a]['receivers'][j] for s,j in conflict]
            return sum(v['errors'][3] if k=='late' else v['frozen']['1536'] for v in rows)
        trials = sum(cases[f'{s}-Return']['records']['Recall']['events'][j]['accepted'] for s,j in conflict)
        yes = sum(v['accepted'] for v in events('Return'))
        false = sum(v['accepted'] for v in events('Novel'))
        enough = (all(delta('Return','One','Addresses',p)<0 and delta('Return','One','Recall',p)<=yes
                      for p in ('early','late')) and delta('Return','One','Recall','final')<=0)
        wrong = (matching() and trials>0 and cost('BorrowOne','late')<cost('Borrow','late')
                 and cost('BorrowOne','final')<=cost('Borrow','final'))
        safe = delta('Novel','One','Recall','late')<=false and delta('Novel','One','Recall','final')<=0
        blocks[name] = dict(accepted=yes,false=false,conflicts=trials,enough=enough,wrong=wrong,safe=safe,
                            inverted=sum(len(v['checks'])==4 for v in events('Complement')))
    def both(k):
        return all(b[k] for b in blocks.values())
    return dict(blocks=blocks,sufficient=both('enough'),wrong=both('wrong'),
                prefer=both('enough') and both('safe'),false_in_both=both('false'))


def anchors(folder,scores,cases):
    for key,digest in PINS.items():
        blob = (folder/(key+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==digest
        anchor = json.loads(blob)
        for seed in BLOCKS['earlier']:
            for task in ('Return','Novel'):
                name = f'{seed}-{task}'
                for arm in ('Recall','Addresses','Borrow'):
                    if key=='summary':
                        assert scores[name]['stats'][arm]==anchor['cases'][name]['stats'][arm]
                    else:
                        assert cases[name]['records'][arm]==anchor[name]['records'][arm]
                        assert all(cases[name][k]==anchor[name][k] for k in ('layout','signs','training','test'))
    for seeds in BLOCKS.values():
        for seed in seeds:
            ref = cases[f'{seed}-Return']
            for task in TASKS:
                entry = cases[f'{seed}-{task}']
                assert ref['training'][:1024]==entry['training'][:1024] and ref['test']==entry['test']
                for rec in entry['records'].values():
                    for j,trace in enumerate(rec['trace']):
                        assert trace[:1025]==ref['records']['Recall']['trace'][j][:1025]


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
    print('Matched C73 histories and scores',summary['decision'])


if __name__=='__main__':
    main()

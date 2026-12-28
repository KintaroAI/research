"""C77. Let the first observed answer replace the archived guess for that pattern."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import one_vote as old
import borrowed_votes as rules
import pair_recall as routing
from one_vote import base,core,four,prior

TASKS = ('Return','Changed','Novel')
NORMAL = ('Addresses','One','Guess')
ARMS = NORMAL+('BorrowOne','BorrowGuess')
BLOCKS = dict(earlier=old.BLOCKS['earlier']+old.BLOCKS['fresh'],fresh=(7701,7702))
PINS = {'summary':'b2e2783be03f320c4c47e811aa7c64bbd100fb26b32b1b177b4e8397ed5b8628',
        'evidence':'d31fcce209da325f563e10da66720be4a3a0a64f3c8b4440543e6f9ec75185b6'}


class Guesses(base.Local):
    def __init__(self,table):
        super().__init__(True)
        # Local.teach overwrites just the visited slot using real counts.
        self.table = list(map(int,table))

    def priority(self):
        allowed,filled,n = super().priority()
        return allowed,filled,n+4


class Receiver(old.Receiver):
    def __init__(self,arm):
        assert arm in ('Guess','BorrowGuess')
        super().__init__('One' if arm=='Guess' else 'BorrowOne')

    def choose(self,width):
        if not self.log['installed']:
            return super().choose(width)
        def age(k):
            c = self.cells[k]
            return c.seen+(4 if isinstance(c,Guesses) else 0)
        rival = min((k for k in self.cells if k!=self.lead),key=age)
        assert width==2
        return [self.lead,rival]

    def reinstate(self):
        table = self.second_table if self.policy=='Borrow' else self.parent.table
        self.parent = c = Guesses(table)
        assert self.priority(c)==(True,True,4,4) and c.seen==c.balance==0
        # Reuse C71's sender admission without initializing C75's four reports.
        routing.Receiver.reinstate(self)
        self.log['restored'] = dict(counts=[h[:] for h in c.counts],seen=c.seen,
                                    table=c.entries(),reserve=c.balance,demoted=bool(c.retired))


def changes(seed):
    entries = [0,0,1,1,2,2,3,3]
    Random(f'changed-entry-{seed}').shuffle(entries)
    return entries


def change_rows(rows,layout,entries):
    pairs = [tuple(sorted((layout[i],layout[(i+1)%8]))) for i in range(8)]
    return [(x,[v^int(x[a]*2+x[b]==h) for v,(a,b),h in zip(y,pairs,entries,strict=True)])
            for x,y in rows]


def alter(table,entry):
    return ''.join(str(int(bit)^(k==entry)) for k,bit in enumerate(table))


def train(arm,rows):
    if arm not in ('Guess','BorrowGuess'):
        return old.train(arm,rows)
    assert len(rows)==1536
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
                  copies=sum(n.log['first'] is not None for n in nets),
                  installed=sum(n.log['installed'] is not None for n in nets))
    return dict(trace=trace,stages=stages,decisions=decisions,end=before,
                events=[n.log for n in nets],budget=budget),elapsed


def evaluate(rec,rows,probe,layout,task,assignment,entries):
    branch = task
    if task=='Changed':
        branch = 'Return'
    live = [[base.answers(x,y[j],[ids[0],*other]) for (x,y),(ids,*other)
             in zip(rows,log,strict=True)] for j,log in enumerate(rec['trace'])]
    def part(a,b):
        return [v for h in live for v in h[a:b]]
    def freeze(leaders,data):
        return [[base.answers(x,y[j],leader) for x,y in data] for j,leader in enumerate(leaders)]
    tests = [probe,prior.shift(probe),prior.shift(prior.shift(probe))]
    tests = [rules.relabel(batch,assignment,i) for i,batch in enumerate(tests)]
    if task=='Changed':
        tests[0] = change_rows(tests[0],layout,entries)
    selected = tests[rules.TASKS[branch]]
    frozen = {'B-before':freeze(rec['stages']['1024']['before']['leaders'],tests[1])}
    for t in (1024,1032,1056,1152,1280,1408,1536):
        frozen[str(t)] = freeze([rules.state_at(rec,j,t) for j in range(8)],selected)
    for k,data in zip('ABC',tests,strict=True):
        frozen[k] = freeze(rec['end']['leaders'],data)
    details = []
    for j,h in enumerate(live):
        def target(offset):
            return base.INDEX[tuple(sorted((layout[(j+offset)%8],layout[(j+offset+1)%8])))]
        event = rec['events'][j]
        truth = ['1001' if bit else '0110' for bit in assignment[j]]
        if task=='Changed':
            truth[0] = alter(truth[0],entries[j])
        wanted = [target(rules.TASKS[branch]),truth[rules.TASKS[branch]]]
        seq = [rules.state_at(rec,j,t)[:2] for t in range(1024,1537)]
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


def revisions(rec,layout,task,assignment,entries):
    """Describe access to the true pair before and after each scheduled revision."""
    offset = 2 if task=='Novel' else 0
    result = []
    for j,event in enumerate(rec['events']):
        pair = {layout[(j+offset)%8],layout[(j+offset+1)%8]}
        k = base.INDEX[tuple(sorted(pair))]
        truth = ('0110','1001')[assignment[j][offset]]
        if task=='Changed':
            truth = alter(truth,entries[j])
        history = []
        for t in ('1152','1280','1408'):
            stage = rec['stages'][t]
            ready = stage['before']['leaders'][j][:2]==[k,truth]
            keep = pair<=set(stage['links'][j])
            gate = rec['decisions'][t][j]
            history.append(dict(exact=ready,protected=ready and gate['reserved'],kept=keep,
                         evicted=event['accepted'] and ready and not keep))
        result.append(history)
    return result


def trial(spec):
    seed,task = spec
    layout = four.setup(seed)['layout']
    assignment = rules.signs(seed)
    entries = changes(seed)
    probe = list(prior.prior.generate(seed,layout,'Fair',(False,False)))
    rows = rules.examples(seed,layout,'Return' if task=='Changed' else task,assignment)
    if task=='Changed':
        rows[1024:] = change_rows(rows[1024:],layout,entries)
    arms = ARMS if task=='Return' else NORMAL
    records,stats,cpu,answers,comparisons,access = {},{},{},{},{},{}
    for i,arm in enumerate(arms):
        rec,cpu[arm] = train(arm,rows)
        records[arm] = rec
        stats[arm],answers[arm] = evaluate(rec,rows,probe,layout,task,assignment,entries)
        access[arm] = revisions(rec,layout,task,assignment,entries)
        for older in arms[:i]:
            a,b = answers[arm],answers[older]
            early = core.compare(dict(a,late=a['early']),dict(b,late=b['early']))
            comparisons[arm+'-'+older] = dict(core.compare(a,b),early=early['late'],early_strict=early['strict'])
        ref = records['Addresses']
        for j,event in enumerate(rec['events']):
            assert all(event[k]==ref['events'][j][k] for k in event if k!='restored')
            stop = event['checks'][-1][0] if event['installed'] else 1536
            assert rec['trace'][j][:stop]==ref['trace'][j][:stop]
            if event['installed'] and arm in ('BorrowGuess','Guess'):
                same = records[arm.replace('Guess','One')]
                assert event['restored']['table']==same['events'][j]['restored']['table']
                assert rec['trace'][j][stop]==same['trace'][j][stop]
            if arm.startswith('Borrow') and assignment[j][0]==assignment[j][1]:
                control = records[arm[6:]]
                assert rec['trace'][j]==control['trace'][j]
                assert rec['end']['digests'][j]==control['end']['digests'][j]
    print(seed,task,'first 32 errors',*(s['live']['32']['errors'] for s in stats.values()),flush=True)
    case = dict(layout=layout,signs=assignment,entries=entries,training=base.encode(rows),
                test=base.encode(probe),records=records)
    return f'{seed}-{task}',dict(stats=stats,comparisons=comparisons,revisions=access),case,cpu


def decide(scores,cases):
    blocks = {}
    for label,seeds in BLOCKS.items():
        def accepts(task):
            return sum(v['accepted'] for i in seeds for v in cases[f'{i}-{task}']['records']['One']['events'])
        def delta(task,b,period):
            rows = [scores[f'{i}-{task}']['comparisons']['Guess-'+b][period] for i in seeds]
            return sum(r['lost']-r['saved'] for r in rows)
        def cost(task,arm,conflicts):
            active = [(f'{i}-{task}',j) for i in seeds
                      for j,(a,b,c) in enumerate(cases[f'{i}-{task}']['signs'])
                      if (not conflicts or a!=b) and cases[f'{i}-{task}']['records']['One']['events'][j]['accepted']]
            return dict(n=len(active),lost=sum(any(r['evicted'] for r in scores[k]['revisions'][arm][j])
                                              for k,j in active),
                        errors=sum(scores[k]['stats'][arm]['receivers'][j]['errors'][3] for k,j in active),
                        test=sum(scores[k]['stats'][arm]['receivers'][j]['frozen']['1536'] for k,j in active))
        nr,nc,nn = map(accepts,TASKS)
        early = (nr>0 and all(delta('Return','Addresses',p)<0 and delta('Return','One',p)<=nr
            for p in ('early','late')) and delta('Return','One','final')<=0)
        g,o = (cost('Return',m,True) for m in ('BorrowGuess','BorrowOne'))
        paid = (g['test']<=o['test'] and all(g[k]<o[k] if label=='earlier' else g[k]<=o[k]
                                             for k in ('lost','errors')))
        changed = {arm:cost('Changed',arm,False) for arm in NORMAL}
        change_delta = delta('Changed','One','late')
        safe = change_delta<=nc and delta('Changed','One','final')<=0
        novel = delta('Novel','One','late')<=nn and delta('Novel','One','final')<=0
        blocks[label] = dict(accepted=nr,changed=nc,novel=nn,early=early,paid=paid,
              borrow_guess=g,borrow_one=o,partial=changed,change_delta=change_delta,safe=safe,novel_safe=novel)
    def both(k):
        return all(r[k] for r in blocks.values())
    wins = both('safe') and sum(r['changed'] for r in blocks.values())>0 and sum(r['change_delta'] for r in blocks.values())<0
    def evictions(arm):
        return sum(r['partial'][arm]['lost'] for r in blocks.values())
    return dict(blocks=blocks,return_help=both('early'),forced=both('paid'),
        fresh_evictions=blocks['fresh']['borrow_one']['lost']>0,
        changed_help=wins,changed_prevention=evictions('Guess')<evictions('One'),
        novel_active=both('novel'),recommend=wins and both('paid') and both('early') and both('novel_safe'))


def anchors(folder,scores,cases):
    for key,digest in PINS.items():
        blob = (folder/(key+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==digest
        anchor = json.loads(blob)
        for seed in BLOCKS['earlier']:
            for task in ('Return','Novel'):
                name = f'{seed}-{task}'
                for arm in (('One','BorrowOne','Addresses') if task=='Return' else ('One','Addresses')):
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
                        assert trace[:1025]==ref['records']['One']['trace'][j][:1025]


def page(scores,cases):
    data = {}
    for name,case in cases.items():
        methods = {}
        for arm,r in case['records'].items():
            methods[arm] = dict(links=[s['links'] for t,s in r['stages'].items() if int(t)>=1024],
                frames=[[[ids[0],vote] for ids,vote,*_ in h[1024:]] for h in r['trace']],
                events=r['events'],revisions=scores[name]['revisions'][arm],stats=scores[name]['stats'][arm])
        data[name] = dict(methods=methods,entries=case['entries'],signs=case['signs'],rows=case['training'][1024:],layout=case['layout'])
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
    print('Matched C75 histories and scores',summary['decision'])


if __name__=='__main__':
    main()

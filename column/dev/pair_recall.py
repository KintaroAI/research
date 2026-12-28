"""C71. Check one frozen parent before reinstating it under a two-pair budget."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import rule_reset as previous
from rule_reset import base,core,four,prior

ARMS = ('Reset','Probe','Addresses','Recall')
TASKS = dict(Return=0,Novel=2,Stay=1)
BLOCKS = dict(earlier=(6501,6502,6601,6602,6801,6802,6901,6902),fresh=(7101,7102))
DATES = tuple(range(128,1536,128))
PINS = {'summary':'481d81b78fcd7ad3678f6a32aa2d85b523fe35ddb11869f904ffd1f0c5a478c2',
        'evidence':'269f99a080a6bdc3eae592d0697743b8d2616352df9c49d7c27f49618100e5fa'}


def stream(seed,layout,task):
    rng = Random(f'learn-{seed}')
    rows = []
    for _ in range(1536):
        draw = [rng.randrange(32) for _ in range(32)]
        x,_ = base.scene(draw,layout,False,False,False,False)
        ring = [x[i] for i in layout[:8]]
        rows.append((x,[a^b for a,b in zip(ring,ring[1:]+ring[:1])]))
    rows[384:1024] = prior.shift(rows[384:1024])
    for _ in range(TASKS[task]):
        rows[1024:] = prior.shift(rows[1024:])
    return rows


class Receiver(core.Revisable):
    def __init__(self,arm):
        super().__init__()
        self.arm = arm
        self.parent = None
        self.scans = self.cleared = 0
        self.log = dict(first=None,second=None,checks=[],accepted=False,installed=None)

    def reinstate(self):
        saved = self.log['first']['leader']
        keep = set(base.PAIRS[saved])|set(base.PAIRS[self.log['second']['leader']])
        current = {i for k in self.cells for i in base.PAIRS[k]}
        keep.update(sorted(current-keep)[:4-len(keep)])
        self.reopen(sorted(keep))
        self.cells[saved] = self.parent if self.arm=='Recall' else base.Local(True)
        self.keys[saved] = self.priority(self.cells[saved])
        self.lead = max(self.keys,key=self.keys.get)
        self.log['installed'] = sorted(keep)

    def step(self,x,answer,t,sorter,total):
        event = self.log
        checking = self.arm!='Reset' and event['second'] is not None and len(event['checks'])<4
        guess,entry = self.predict(x,1 if checking else 2)
        if checking:
            saved = event['first']['leader']
            prediction = self.parent.table[base.patch(x,saved)]
            entry[0].append(saved)
        # Only the binary correctness signal enters the update.
        correct = guess==answer
        if not correct and event['second'] is None:
            self.scans += 1
            leader = self.cells[self.lead]
            first = event['first']
            if (not first or first['leader']!=self.lead) and previous.trusted(leader):
                key = 'second' if first else 'first'
                event[key] = dict(scene=t,leader=self.lead,seen=leader.seen)
                if not first and self.arm!='Reset':
                    self.parent = deepcopy(leader)
                previous.reset(self,sorter,'Senders')
                self.cleared += 192 if sorter else 0
        report = self.feedback(correct)
        if sorter:
            sorter.observe(x,report,total)
        if checking:
            checks = event['checks']
            checks.append([t,prediction,int(prediction==report)])
            if len(checks)==4:
                event['accepted'] = all(v[2] for v in checks)
                if event['accepted'] and self.arm in ('Addresses','Recall'):
                    self.reinstate()
                self.parent = None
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


def state_at(rec,j,t):
    if t==1536:
        return rec['end']['leaders'][j]
    ids,*other = rec['trace'][j][t]
    return [ids[0],*other]


def evaluate(rec,rows,probe,layout,task):
    live = [[base.answers(x,y[j],[ids[0],*other]) for (x,y),(ids,*other)
             in zip(rows,log,strict=True)] for j,log in enumerate(rec['trace'])]
    def part(a,b):
        return [v for h in live for v in h[a:b]]
    def freeze(leaders,data):
        return [[base.answers(x,y[j],leader) for x,y in data] for j,leader in enumerate(leaders)]
    tests = [probe,prior.shift(probe),prior.shift(prior.shift(probe))]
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
        wanted = [target(TASKS[task]),'0110']
        seq = [state_at(rec,j,t)[:2] for t in range(1024,1537)]
        stable = 1+max((i for i,v in enumerate(seq) if v!=wanted),default=-1)
        start = event['checks'][-1][0]-1024 if event['installed'] is not None else len(seq)
        archived = event['first']['leader'] if event['first'] else None
        post = [v for v in seq[max(0,start):-1] if v[0]==archived]
        details.append(dict(errors=[sum(v[0] for v in h[1024:1024+n]) for n in (8,32,128,512)],
            frozen={k:sum(x[0] for x in q[j]) for k,q in frozen.items()},
            first=seq.index(wanted) if wanted in seq else None,stable=stable if stable<=512 else None,
            exact=seq[-1]==wanted,ready=archived==target(0) and seq[0]==[target(1),'0110'],
            uses_A=seq[:-1].count([target(0),'0110']),uses_B=seq[:-1].count([target(1),'0110']),
            reentered=len(post),restored=sum(v[1]=='0110' for v in post)))
    scores = dict(lifetime=base.totals(part(0,1536)),prefix=base.totals(part(384,1024)),
                  live={str(n):base.totals(part(1024,1024+n)) for n in (8,32,128,512)},
                  frozen={k:base.totals([x for h in v for x in h]) for k,v in frozen.items()},
                  receivers=details)
    return scores,dict(early=part(1024,1056),late=part(1024,1536),final=[v for h in frozen['1536'] for v in h])


def trial(spec):
    seed,task = spec
    layout = four.setup(seed)['layout']
    rows = stream(seed,layout,task)
    probe = list(prior.prior.generate(seed,layout,'Fair',(False,False)))
    records,stats,cpu,answers,comparisons = {},{},{},{},{}
    for i,arm in enumerate(ARMS):
        rec,cpu[arm] = train(arm,rows)
        records[arm] = rec
        stats[arm],answers[arm] = evaluate(rec,rows,probe,layout,task)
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
                parent = records['Probe']
                assert event['checks']==parent['events'][j]['checks']
                assert rec['trace'][j][:t+4]==parent['trace'][j][:t+4]
    print(seed,task,'checked',stats['Recall']['live']['32']['n'],'first 32 errors',
          *(s['live']['32']['errors'] for s in stats.values()),flush=True)
    case = dict(layout=layout,training=base.encode(rows),test=base.encode(probe),records=records)
    return f'{seed}-{task}',dict(stats=stats,comparisons=comparisons),case,cpu


def decide(scores,evidence):
    blocks = {}
    for name,seeds in BLOCKS.items():
        def difference(task,other,k):
            pairs = [scores[f'{s}-{task}']['comparisons']['Recall-'+other][k] for s in seeds]
            return sum(d['current']-d['other'] for d in pairs)
        def exact(task,arm):
            return sum(v['exact'] for seed in seeds for v in scores[f'{seed}-{task}']['stats'][arm]['receivers'])
        def wins(arm):
            return (difference('Return',arm,'early')<0 and difference('Return',arm,'late')<0 and
                    exact('Return','Recall')>=exact('Return',arm))
        novel = [v for s in seeds for v in evidence[f'{s}-Novel']['records']['Recall']['events']]
        quantity = sum(len(v['checks'])==4 for v in novel)
        false = sum(v['accepted'] for v in novel)
        same = all(evidence[f'{s}-Stay']['records']['Recall']['trace']==
                   evidence[f'{s}-Stay']['records']['Reset']['trace'] for s in seeds)
        blocks[name] = dict(recovery=wins('Reset') and wins('Probe'),
            votes=difference('Return','Addresses','early')<0,false=false,decisions=quantity,
            joint=difference('Return','Reset','late')+difference('Novel','Reset','late')<0,
            novel=exact('Novel','Recall')+1>=exact('Novel','Reset'),stay=same)
    attempts = sum(b['decisions'] for b in blocks.values())
    gate = attempts>0 and 8*sum(b['false'] for b in blocks.values())<=attempts
    victory = all(b['recovery'] for b in blocks.values())
    votes = all(b['votes'] for b in blocks.values())
    safe = gate and all(b['joint'] and b['novel'] and b['stay'] for b in blocks.values())
    return dict(blocks=blocks,recovery=victory,votes=votes,false_ok=gate,safe=safe,recommend=victory and votes and safe)


def anchors(folder,scores,cases):
    for key,digest in PINS.items():
        blob = (folder/(key+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==digest
        archive = json.loads(blob)
        for seed in BLOCKS['earlier']:
            old = f'{seed}-Changed'
            for task in TASKS:
                name = f'{seed}-{task}'
                for arm in ARMS:
                    if key=='summary':
                        ref = archive['cases'][old]['stats']['Senders']
                        now = scores[name]['stats'][arm]
                        assert now['prefix']==ref['post']
                        assert now['frozen']['B-before']==ref['new']['1024']
                    else:
                        prev = archive[old]
                        case = cases[name]
                        assert prev['training']==case['training'][:1024]
                        assert prev['test']==case['test'] and prev['layout']==case['layout']
                        rec,ref = case['records'][arm],prev['records']['Senders']
                        assert rec['stages']['1024']['before']==ref['end']
                        assert [h[:1024] for h in rec['trace']]==ref['trace']
                        for t,stage in ref['stages'].items():
                            assert rec['stages'][t]==dict(stage,sender_bins=192)
                        for t,v in ref['decisions'].items():
                            assert rec['decisions'][t]==v
                        for j,d in enumerate(rec['events']):
                            first = d['first']
                            assert (first if first and first['scene']<=1024 else None)==ref['alarms'][j]
                            assert d['second'] is None or d['second']['scene']>1024
    for seeds in BLOCKS.values():
        for seed in seeds:
            items = [cases[f'{seed}-{k}'] for k in TASKS]
            for obj in items:
                assert obj['test']==items[0]['test']
                assert obj['training'][:1024]==items[0]['training'][:1024]
                assert [x[:24] for x in obj['training']]==[x[:24] for x in items[0]['training']]
                for arm in ARMS:
                    for a,b in zip(obj['records'][arm]['trace'],items[0]['records']['Reset']['trace'],strict=True):
                        assert a[:1025]==b[:1025]


def page(scores,cases):
    data = {}
    for name,case in cases.items():
        methods = {}
        for arm,r in case['records'].items():
            methods[arm] = dict(links=[s['links'] for t,s in r['stages'].items() if int(t)>=1024],
                frames=[[[ids[0],vote] for ids,vote,*_ in h[1024:]] for h in r['trace']],
                events=r['events'],stats=scores[name]['stats'][arm])
        data[name] = dict(methods=methods,rows=case['training'][1024:],layout=case['layout'])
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
    print('Matched C70 Senders through 1024',summary['decision'])


if __name__=='__main__':
    main()

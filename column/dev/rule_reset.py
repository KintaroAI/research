"""C70. Clear sender evidence, local ballots or both after a trusted rule breaks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import supported_pairs as prior
from supported_pairs import base, core, four, BLOCKS, TASKS

ARMS = ('Support','Senders','Votes','Both')
DATES = tuple(range(128,1024,128))
PINS = {'summary':'ffe48e9444b5e139831d3090f8d358551790f1216bccbbea46f63accc1120d57',
        'evidence':'a8d802ff02c3108973b7c1a25248310b121f227ccba7993bc48f25f6e87495e2'}


def examples(seed,layout,task):
    stream = Random(f'learn-{seed}')
    rows = []
    for _ in range(1024):
        draw = [stream.randrange(32) for _ in range(32)]
        x,_ = base.scene(draw,layout,False,False,False,False)
        ring = [int(z<16) for z in draw[24:]] if task=='Hidden' else [x[i] for i in layout[:8]]
        rows.append((x,[a^b for a,b in zip(ring,ring[1:]+ring[:1])]))
    if task=='Changed':
        rows[384:] = prior.shift(rows[384:])
    return rows


def trusted(leader):
    return leader.seen>=32 and all(sum(h)>0 for h in leader.counts) and leader.minimum()==0


def reset(net,sorter,arm):
    """Clear prior information only. Pending pair indices and their current inputs stay."""
    assert net.pending is not None
    if arm in ('Votes','Both'):
        for i in net.cells:
            net.cells[i] = base.Local(True)
            net.keys[i] = net.priority(net.cells[i])
    if arm in ('Senders','Both') and sorter is not None:
        for groups in sorter.bins:
            for hist in groups:
                hist[:] = [0]*4


def train(arm,rows):
    assert arm in ARMS and len(rows)==1024
    nets = [core.Revisable() for _ in range(8)]
    sorters = [base.Sorter() for _ in nets]
    trace,stages,decisions = [[] for _ in nets],{},{}
    alarms = [None]*8
    elapsed = 0.
    scans = counts = ballots = cleared = 0
    for start in range(0,len(rows),128):
        begin = process_time()
        for t,(x,y) in enumerate(rows[start:start+128],start+1):
            if sorters:
                activity = sum(x)
            for j,net in enumerate(nets):
                guess,entry = net.predict(x,2)
                correct = guess==y[j]
                if not correct and alarms[j] is None:
                    scans += 1
                    leader = net.cells[net.lead]
                    if trusted(leader):
                        alarms[j] = dict(scene=t,seen=leader.seen,leader=net.lead)
                        reset(net,sorters[j] if sorters else None,arm)
                        if arm in ('Votes','Both'):
                            ballots += len(net.cells)
                        if arm in ('Senders','Both') and sorters:
                            cleared += 192
                report = net.feedback(correct)
                if sorters:
                    sorters[j].observe(x,report,activity)
                    counts += len(x)
                trace[j].append(entry)
        elapsed += process_time()-begin
        before = core.observe(nets)
        if t==1024:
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
        if t==896:
            sorters.clear()
        elapsed += process_time()-begin
        assert all(len(n.cells)==6 for n in nets)
        stages[str(t)] = dict(before=before,after=core.observe(nets),scores=scores,links=links,
                              pairs=6,sender_bins=192 if sorters else 0)
    budget = dict(peak=276,calls=sum(len(h[0]) for log in trace for h in log),
                  counts=counts,sorts=len(stages)*8,scans=scans,cleared_bins=cleared,cleared_pairs=ballots)
    return dict(trace=trace,stages=stages,decisions=decisions,end=before,alarms=alarms,budget=budget),elapsed


def interval(rec,j,t,target):
    stage = rec['stages'][str(t)]
    stop = rec['stages'][str(t+128)]['before'] if t<896 else rec['end']
    leaders = [[ids[0],table] for ids,table,*_ in rec['trace'][j][t:t+128]]
    assert leaders[0]==stage['after']['leaders'][j][:2]
    leaders.append(stop['leaders'][j][:2])
    wanted = [target,'0110']
    exact = [x==wanted for x in leaders]
    stable = 1+max((i for i,s in enumerate(exact) if not s),default=-1)
    checks = [k for k,(ids,*_) in enumerate(rec['trace'][j][t:t+128],1) if target in ids]
    return dict(available=set(base.PAIRS[target])<=set(stage['links'][j]),
                before=stage['before']['leaders'][j][:2]==wanted,immediate=exact[0],end=exact[-1],
                first=exact.index(True) if any(exact) else None,stable=stable if stable<=128 else None,
                checks=len(checks),first_check=min(checks,default=None))


def evaluate(rec,rows,probe,layout,task):
    changed = task=='Changed'
    live = [[base.answers(x,y[j],[ids[0],*other]) for (x,y),(ids,*other)
             in zip(rows,history,strict=True)] for j,history in enumerate(rec['trace'])]
    def period(a,b):
        return [v for h in live for v in h[a:b]]
    def freeze(state,data):
        return [[base.answers(x,y[j],leader) for x,y in data] for j,leader in enumerate(state['leaders'])]
    old,new = {},{}
    alternative = prior.shift(probe) if changed else None
    for k,s in rec['stages'].items():
        for side in ('before','after'):
            key = k+'-'+side
            old[key] = freeze(s[side],probe)
            if changed and int(k)>=384:
                new[key] = freeze(s[side],alternative)
    old['1024'] = freeze(rec['end'],probe)
    if changed:
        new['1024'] = freeze(rec['end'],alternative)
    receivers = []
    for j,h in enumerate(live):
        def target(offset):
            return base.INDEX[tuple(sorted((layout[(j+offset)%8],layout[(j+offset+1)%8])))]
        def frozen(data):
            return {k:sum(x[0] for x in v[j]) for k,v in data.items()}
        item = dict(errors=[sum(v[0] for v in h[t:t+128]) for t in range(0,1024,128)],
                    old=frozen(old),new=frozen(new),access=[],conflicts=[])
        if task!='Hidden':
            item['access'] = [interval(rec,j,t,target(int(changed))) for t in DATES[2:]]
        if changed:
            old_id = target(0)
            for t in DATES[2:]:
                stale,disagree = [],[]
                for w in range(t,t+128):
                    ids,table,*_ = rec['trace'][j][w]
                    if ids[0]==old_id and table=='0110':
                        stale.append(h[w][0])
                    if rows[w][1][j-1]!=rows[w][1][j]:
                        disagree.append(h[w][0])
                item['conflicts'].append(dict(stale=len(stale),stale_errors=sum(stale),
                                              disagree=len(disagree),errors=sum(disagree)))
        receivers.append(item)
    def pooled(data):
        return {k:base.totals([v for h in hist for v in h]) for k,hist in data.items()}
    post = period(384,1024)
    stats = dict(receivers=receivers,old=pooled(old),new=pooled(new),post=base.totals(post),
                 blocks=[base.totals(period(t,t+128)) for t in range(0,1024,128)],
                 first=base.totals(period(384,640)),extra=base.totals(period(640,1024)),
                 lifetime=base.totals(period(0,1024)))
    return stats,dict(late=post,final=[v for h in (new or old)['1024'] for v in h])


def trial(spec):
    seed,task = spec
    layout = four.setup(seed)['layout']
    rows = examples(seed,layout,task)
    probe = list(prior.prior.generate(seed,layout,'Hidden' if task=='Hidden' else 'Fair',(False,False)))
    records,stats,cpu,answers,comparisons = {},{},{},{},{}
    for i,arm in enumerate(ARMS):
        rec,cpu[arm] = train(arm,rows)
        records[arm] = rec
        stats[arm],answers[arm] = evaluate(rec,rows,probe,layout,task)
        ref = records['Support']
        assert rec['alarms']==ref['alarms']
        for j,d in enumerate(rec['alarms']):
            end = d['scene'] if d else 1024
            assert rec['trace'][j][:end]==ref['trace'][j][:end]
        for previous in ARMS[:i]:
            comp = core.compare(answers[arm],answers[previous])
            comparisons[arm+'-'+previous] = dict(post=comp['late'],strict=comp['strict'],final=comp['final'])
    print(seed,task,'alarms',sum(a is not None for a in ref['alarms']),'final errors',
          *((s['new'] or s['old'])['1024']['errors'] for s in stats.values()),flush=True)
    case = dict(layout=layout,training=base.encode(rows),test=base.encode(probe),records=records)
    return f'{seed}-{task}',dict(stats=stats,comparisons=comparisons),case,cpu


def decide(scores,evidence):
    blocks = {}
    for name,seeds in BLOCKS.items():
        rows = [scores[f'{s}-Changed'] for s in seeds]
        bad = sum(d is not None and (task!='Changed' or d['scene']<385)
                  for seed in seeds for task in TASKS
                  for d in evidence[f'{seed}-{task}']['records']['Support']['alarms'])
        def amount(arm,i,k):
            return sum(r['access'][i][k] for row in rows for r in row['stats'][arm]['receivers'])
        def wins(arm,ref,strict=False):
            keys = ('post','final','strict') if strict else ('post','final')
            pairs = [r['comparisons'][arm+'-'+ref] for r in rows]
            return all(sum(c[k]['saved']-c[k]['lost'] for c in pairs)>0 for k in keys)
        enough = 4*len(seeds)
        solved = {a:amount(a,-1,'end') for a in ARMS}
        prefer = {a:bad==0 and wins(a,'Support',True) and solved[a]>=max(solved['Support'],enough)
                  for a in ARMS[1:]}
        sender = all(wins(a,b) and any(amount(a,i,'available')>amount(b,i,'available') for i in (2,4))
                     for a,b in [('Senders','Support'),('Both','Votes')])
        votes = wins('Votes','Support') and wins('Both','Senders')
        double = wins('Both','Senders') and wins('Both','Votes')
        blocks[name] = dict(false_alarms=bad,solved=solved,practice=solved['Support']>=enough,
                            qualified=prefer,senders=sender,votes=votes,double=double)
    both = lambda k:all(b[k] for b in blocks.values())
    return dict(blocks=blocks,practice=both('practice'),senders=both('senders'),votes=both('votes'),
                preferred=[a for a in ARMS[1:] if all(b['qualified'][a] for b in blocks.values())
                           and ((a=='Both')==both('double'))])


def anchors(folder,scores,cases):
    for k,digest in PINS.items():
        blob = (folder/(k+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==digest
        anchor = json.loads(blob)
        for name,item in cases.items():
            if k=='summary':
                old = anchor['cases'][name]
                current = scores[name]['stats']['Support']
                assert current['blocks'][:5]==old['stats']['Support']['blocks']
                assert current['first']==old['stats']['Support']['late']
                for dest,src in [('old','stats'),('new','new')]:
                    if old[src]:
                        for t,stats in old[src]['Support']['frozen'].items():
                            assert current[dest]['640-before' if t=='640' else t]==stats
            else:
                old = anchor[name]
                assert item['layout']==old['layout'] and item['test']==old['test']
                assert item['training'][:640]==old['training']
                past,rec = old['records']['Support'],item['records']['Support']
                assert rec['stages']['640']['before']==past['end']
                assert [h[:640] for h in rec['trace']]==past['trace']
                for t,stage in past['stages'].items():
                    assert dict(rec['stages'][t],sender_bins=stage['sender_bins'])==stage
                for t,decisions in old['decisions']['Support'].items():
                    assert rec['decisions'][t]==decisions


def page(scores,cases):
    data = {}
    for name,case in cases.items():
        methods = {}
        for arm,r in case['records'].items():
            stats = scores[name]['stats'][arm]
            methods[arm] = dict(links=[s['links'] for t,s in r['stages'].items() if int(t)>=384],
                frames=[[[ids[0],vote] for ids,vote,*_ in h[384:]] for h in r['trace']],
                alarms=r['alarms'],stats=stats)
        data[name] = dict(methods=methods,rows=case['training'][384:],layout=case['layout'])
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
    print('Matched C69 through 640',summary['decision'])


if __name__=='__main__':
    main()

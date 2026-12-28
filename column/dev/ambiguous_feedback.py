"""C82. Ask each neighbor for its other reader's report before accepting feedback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import reader_feedback as c81
from reader_feedback import c80,base,old,six,N,STEPS,TEST,ACTIVE

GROUPS = {'archive':(8001,8002),'fresh':(8201,8202)}
GAPS = {'Adjacent':2,'Opposite':4,'Across':3}
ARMS = ('Relay','Readers','Direct','Yoked')
PINS = {'summary':'53ec08289148424d1a40369290f093b24b7b178fe86a07d0b75cb78d8044c8ab',
        'evidence':'91869dda4b83768fa8c995706feac474d26fa431b0432817255d3ea776d3f095'}


def wiring(top,mapping):
    """For each input wire, find the other writer and that writer's other reader."""
    readers = c81.routes(top,mapping)
    def relay(i,edge):
        other, = [j for j in N if i!=j and edge in readers[j]]
        report, = set(readers[other])-{edge}
        return report
    return [(a,b,relay(i,a),relay(i,b)) for i,(a,b) in enumerate(readers)]


def compatible(a,b,c,d):
    """a and b are local. c arrives through a and d through b."""
    return not (a or b or c or d) or (a!=d and b!=c)


class Sender(c81.Receiver):
    def observe(self,t,x,guess,failed,allowed,direct,donor):
        if self.learner is None:
            if failed and allowed and self.log['wake'] is None:
                self.log['wake'] = t
                self.learner = c80.Node(self.slots)
                self.mask = donor() if self.arm=='Yoked' else None
            return
        n = len(self.log['trace'])
        if self.arm=='Relay':
            accept = allowed
        elif self.arm=='Yoked':
            accept = self.mask[n-1]
        else:
            accept = True
        if accept:
            correct = direct if self.arm=='Direct' else not failed
            assert correct is not None
            self.learner.feedback(x,correct)
            self.log['targets'].append(str(guess ^ int(not correct)))
        else:
            # Both checks are paid. Release the pending prediction without teaching.
            self.learner.bank.pending = None
            self.log['targets'].append('.')
        if n%128:
            return
        bank = self.learner.bank
        self.state = bank.state()
        block = dict(state=self.state,digest=bank.digest(),revision=None)
        self.log['blocks'].append(block)
        if n==ACTIVE:
            self.learner = None
        elif t<STEPS:
            block['revision'] = self.learner.revise(n)

    def finish(self):
        if self.learner is not None:
            self.state = self.learner.bank.state()
        self.log['end'] = self.state
        self.log['targets'] = ''.join(self.log['targets'])
        return self.log


def train(arm,states,mapping,starts,scenes,donors=None):
    assert not six.Cell.live and (arm=='Yoked')==(donors is not None)
    six.Cell.peak = six.Cell.created = 0
    start = process_time()
    relay = arm!='Readers'
    wires = wiring(states[8:],mapping) if relay else c81.routes(states[8:],mapping)
    cells = [Sender(states[j],starts[j],arm) for j in N]
    messages,outputs,flags,allowed = [],[],[],[]
    for t,(x,extra,errors,label) in enumerate(scenes,1):
        sent = [q.predict(x) for q in cells]
        high = c81.predict_upper(states[8:],mapping,sent,extra)
        misses = errors(high)
        inferred = [misses[edge[0]] & misses[edge[1]] for edge in wires]
        ok = ([int(compatible(*(misses[i] for i in edge))) for edge in wires]
              if relay else [1]*8)
        for j,q in enumerate(cells):
            taught = label(j,sent[j]) if arm=='Direct' and q.learner is not None else None
            q.observe(t,x,sent[j],inferred[j],ok[j],taught,lambda k=j:donors(k))
        messages.append(base.bits(sent))
        outputs.append(base.bits(high))
        flags.append(base.bits(inferred))
        allowed.append(base.bits(ok))
    logs = [q.finish() for q in cells]
    n = sum(len(o['trace']) for o in logs)
    learned = n-sum(o['targets'].count('.') for o in logs)
    ranks = sum(bool(b['revision']) for o in logs for b in o['blocks'])
    size = len(outputs)
    costs = dict(attempts=n,updates=learned,train=2*n,frozen=size*16-n,feedback=size*8,
                 returned=size*16,relay=16*size*int(relay),direct=n*int(arm=='Direct'),
                 senders=24*learned,ranks=ranks,peak=six.Cell.peak,created=six.Cell.created)
    return dict(messages=messages,outputs=outputs,flags=flags,allowed=allowed,
                logs=logs,costs=costs),process_time()-start


def retrieve(others,j):
    """No assigned role or target index. Query on a wake using only other runs of this cell."""
    reports = [o[j]['targets'] for o in others if o[j]['wake'] is not None]
    if len(reports)==1 and len(reports[0])==ACTIVE:
        return [int(z!='.') for z in reports[0]]
    return [1]*ACTIVE


def episodes(seed,item,earlier):
    order = item['layout']
    known = {s[:24] for s in item['lower']}
    for rows in item['sources'].values():
        for s in rows:
            known.update((s[:24],s[24:48]))
    known.update(earlier)
    for label,gap in GAPS.items():
        group = []
        for j in N:
            rng = Random(f'relay-{seed}-{label}-{j}')
            after = rng.randint(1,128)
            starts = [[order[k],order[(k+1)%8]] for k in N]
            changes = [j,(j+gap)%8]
            pairs = [s.copy() for s in starts]
            for k,h in zip(changes,rng.sample(order[8:],2),strict=True):
                pairs[k][rng.randrange(2)] = h
            stream,rows = [],[]
            for i in range(STEPS+TEST):
                while True:
                    x = [rng.randrange(2) for _ in range(24)]
                    raw = base.bits(x)
                    if raw not in known:
                        known.add(raw)
                        break
                extra = [rng.randrange(2) for _ in range(16)]
                y = [x[a]^x[b] for a,b in (starts if i<after else pairs)]
                rows.append((x,extra,y,old.relations(y,2)))
                stream.append(raw+base.bits(extra))
            spec = dict(after=after,changes=changes,pairs=list(map(sorted,pairs)))
            group.append((spec,stream,rows))
        yield label,group


def assess(record,spec,rows,states,mapping):
    changed = spec['changes']
    after = spec['after']
    affected = sorted({k for j in changed for k in (j,(j-2)%8)})
    final = [o['end'] for o in record['logs']]
    cells = []
    for k,log in enumerate(record['logs']):
        def exact(q):
            return q[1]=='0110' and list(base.PAIRS[q[0]])==spec['pairs'][k]
        blocks = []
        for i,b in enumerate(log['blocks']):
            q = b['state']
            block = log['targets'][128*i:128*(i+1)]
            blocks.append(dict(pair=list(base.PAIRS[q[0]]),table=q[1],exact=exact(q),
                               updates=128-block.count('.')))
        n = len(log['trace'])
        cells.append(dict(wake=log['wake'],attempts=n,updates=n-log['targets'].count('.'),
                          blocks=blocks,exact=exact(final[k]),test=0,live=0,wrong=0,
                          accepted_wrong=0,missed=0,flipped=0,ties=0))
    metrics = dict(pre=0,live=0,late=0,test=0,other_live=0,other_test=0,refused=0,
                   inferred=0,affected=affected,cells=cells,costs=record['costs'])
    first = None
    for i,(x,extra,y,z) in enumerate(rows):
        test = i>=STEPS
        if test:
            sent = [c80.forecast(q,x) for q in final]
            upper = c81.predict_upper(states[8:],mapping,sent,extra)
        else:
            sent = list(map(int,record['messages'][i]))
            upper = list(map(int,record['outputs'][i]))
        if i<after:
            metrics['pre'] += sum(a^b for a,b in zip(sent+upper,y+z,strict=True))
        phase = 'test' if test else 'live'
        failures = [a^b for a,b in zip(upper,z,strict=True)]
        lower = [a^b for a,b in zip(sent,y,strict=True)]
        if not test and not first and sum(lower)>=2:
            first = dict(scene=i+1,lower=base.bits(lower),upper=base.bits(failures),
                         flags=record['flags'][i],allowed=record['allowed'][i])
        for k,r in enumerate(cells):
            if i>=after:
                r[phase] += lower[k]
                metrics[phase if k in affected else 'other_'+phase] += failures[k]
                if STEPS-256<=i<STEPS and k in affected:
                    metrics['late'] += failures[k]
            if test:
                continue
            allow = int(record['allowed'][i][k])
            metrics['refused'] += 1-allow
            metrics['inferred'] += allow*(int(record['flags'][i][k])^lower[k])
            t = r['wake']
            if t is None or not t<=i<t+r['attempts']:
                continue
            log = record['logs'][k]
            ids,table,*_ = log['trace'][i-t]
            r['ties'] += table[base.patch(x,ids[0])]=='.'
            r['wrong'] += lower[k]
            report = log['targets'][i-t]
            if report!='.':
                r['accepted_wrong'] += lower[k]
                if int(report)!=y[k]:
                    r['missed' if lower[k] else 'flipped'] += 1
    metrics['first'] = first
    return metrics


def summarize(stats):
    a = {k:sum(q[k] for q in stats) for k in
         ('pre','live','late','test','other_live','other_test','refused','inferred')}
    for k in stats[0]['costs']:
        values = [s['costs'][k] for s in stats]
        a[k] = max(values) if k=='peak' else sum(values)
    return a


def collect(runs,arm):
    stats = [r['stats'][arm] for r in runs]
    total = summarize(stats)
    changed = []
    unaffected = []
    for r,case in zip(runs,stats,strict=True):
        for i,c in enumerate(case['cells']):
            (changed if i in r['spec']['changes'] else unaffected).append(c)
    all_cells = changed+unaffected
    def add(k,cells):
        return sum(c[k] for c in cells)
    total.update(solved=add('exact',changed),retained=add('exact',unaffected),
        lower=add('test',changed),other_lower=add('test',unaffected),
        harm=add('live',unaffected),false=sum(c['wake'] is not None for c in unaffected),
        missing=sum(c['wake'] is None for c in changed),
        incomplete=sum(c['wake'] is not None and c['attempts']!=ACTIVE for c in all_cells),
        changed_attempts=add('attempts',changed),changed_updates=add('updates',changed),
        wrong=add('wrong',changed),accepted_wrong=add('accepted_wrong',changed),
        missed=add('missed',all_cells),flipped=add('flipped',all_cells),ties=add('ties',all_cells))
    return total


def decide(layouts):
    reports = {}
    for group,seeds in GROUPS.items():
        reports[group] = {}
        for label in GAPS:
            groups = [layouts[str(s)]['cases'][label] for s in seeds if layouts[str(s)]['cases']]
            cases = sum(groups,[])
            if not cases:
                reports[group][label] = None
                continue
            n = len(cases)
            readers = len(cases[0]['stats']['Relay']['affected'])
            late,test = 256*n*readers,TEST*n*readers
            scores = {arm:collect(cases,arm) for arm in ARMS}
            relay,one,direct,yoked = scores.values()
            def passes(a):
                return (a['solved']*8>=7*2*n and a['late']*5<=late and a['test']*10<=test
                        and a['retained']==6*n and not any(a[k] for k in
                        ('false','missing','incomplete','pre','other_live','other_test','harm',
                         'other_lower','missed','flipped')))
            check = all(c['same'] for c in cases) and not relay['refused']
            clean = (passes(relay) and not relay['inferred'] and
                     (relay['late']-direct['late'])*10<=late and
                     (relay['test']-direct['test'])*10<=test and (label!='Across' or check))
            matched = (not any(a['incomplete'] or a['false'] or a['missing'] for a in (relay,yoked))
                       and all(c['matched'] for c in cases) and all(
                           collect(g,'Relay')['updates']==collect(g,'Yoked')['updates'] for g in groups))
            selective = matched and relay['test']<yoked['test'] and (
                relay['missed']+relay['flipped']<yoked['missed']+yoked['flipped'])
            wins = all(relay[k]+relay['other_'+k]<one[k]+one['other_'+k] for k in ('live','test'))
            reference = passes(direct) and len(groups)==len(seeds)
            denom = sum((STEPS-c['spec']['after'])*readers for c in cases)
            reports[group][label] = dict(n=n,live=denom,late=late,test=test,stats=scores,matched=matched,
                same=check,selection=selective,practical=wins,reference=reference,
                verdict=('inconclusive' if not reference else 'pass' if clean else 'fail'))
    return reports


def run(seed,archive,earlier):
    fresh = archive is None
    elapsed = None
    if fresh:
        item,rows,_ = c80.problem(seed)
        ready,elapsed = c80.train('Ready',item,rows)
        item['records'] = {'Ready':ready}
    else:
        item = archive
        ready = item['records']['Ready']
    mapping = item['mapping']
    states = [o['blocks'][-1]['state'] if o['blocks'] else None for o in ready['logs']]
    valid = [bool(q and c80.exact(q,item['layout'] if i<8 else mapping,i%8,1 if i<8 else 2))
             for i,q in enumerate(states)]
    layout = dict(ok=valid,start=ready['costs'],states=states,mapping=mapping,cases={})
    evidence = dict(fresh=item if fresh else None,cases={})
    times = dict(start=elapsed,cases={})
    if not all(valid):
        assert fresh
        return str(seed),layout,evidence,times
    layout['wires'] = wiring(states[8:],mapping)
    for label,batch in episodes(seed,item,earlier):
        controls = []
        for spec,stream,rows in batch:
            controls.append(train('Relay',states,mapping,item['initial'],c81.live(rows,False)))
        data,summary,resources = [],[],[]
        for i,(spec,stream,rows) in enumerate(batch):
            others = [rec['logs'] for k,(rec,_) in enumerate(controls) if k!=i]
            def donor(j):
                return retrieve(others,j)
            records,metrics,usage = {},{},{}
            for arm in ARMS:
                if arm=='Relay':
                    rec,seconds = controls[i]
                else:
                    rec,seconds = train(arm,states,mapping,item['initial'],c81.live(rows,arm=='Direct'),
                                        donor if arm=='Yoked' else None)
                records[arm],usage[arm] = rec,seconds
                metrics[arm] = assess(rec,spec,rows,states,mapping)
            same = all(rec[k]==records['Relay'][k] for rec in records.values()
                       for k in ('messages','outputs','logs'))
            matched = all(sum(g[j]['wake'] is not None and len(g[j]['targets'])==ACTIVE
                              for g in others)==1 for j,r in enumerate(records['Yoked']['logs'])
                          if r['wake'] is not None)
            data.append(dict(data=stream,records=records))
            summary.append(dict(spec=spec,stats=metrics,same=same,matched=matched))
            resources.append(usage)
        evidence['cases'][label] = data
        layout['cases'][label] = summary
        times['cases'][label] = resources
    return str(seed),layout,evidence,times


def reserved(folder):
    for name,digest in PINS.items():
        blob = (folder/(name+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==digest
        if name=='evidence':
            prior = json.loads(blob)
    return {int(seed):{r[:24] for c in v['cases'].values() for r in c['data']}
            for seed,v in prior.items() if int(seed) in GROUPS['archive']}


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
    seeds = [s for seq in GROUPS.values() for s in seq]
    earlier = reserved(args.prior)
    archive = c81.anchors(args.base)
    cases,logs,times = {},{},{}
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(run,k,archive.get(str(k)),earlier.get(k,set())) for k in seeds]
        for job in jobs:
            k,s,d,t = job.result()
            cases[k],logs[k],times[k] = s,d,t
            print(k,sum(s['ok']),{name:[collect(group,a)['test'] for a in ARMS]
                                  for name,group in s['cases'].items()},flush=True)
    summary = dict(layouts=cases,decision=decide(cases))
    payload = base.data(summary)
    viewer = Path(__file__).with_suffix('.html.in').read_text().replace('@DATA@',payload)
    files = {'summary.json':payload,'evidence.json':base.data(logs),'resources.json':base.data(times),
             'comparison.html':viewer}
    args.out.mkdir(parents=True)
    manifest = []
    for name,value in files.items():
        blob = (value+'\n').encode()
        (args.out/name).write_bytes(blob)
        manifest.append(f'{sha256(blob).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(manifest))
    print('Pinned C80/C81')
    for group,cases in summary['decision'].items():
        print(group,{k:v and v['verdict'] for k,v in cases.items()})


if __name__=='__main__':
    main()

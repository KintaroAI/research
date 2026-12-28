"""C79. Predict across both layers before applying either local correctness signal."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import frozen_messages as old
from frozen_messages import base,six

SEEDS = (7401,7402,7901,7902)
N = range(8)
PINS = {'summary':'4bd08ae5ef9005fb9f32f6202b8afeea48ea366b6d6acb188e80c3233781079b',
        'evidence':'9a3cd3ee9ed996b763e2e0a9e477fe71e0c5124a7487429211ae24f4fa1bd5dd'}
POINTS = dict(Staged=('Learned',1024),Concurrent1024=('Concurrent',1024),
              Concurrent2048=('Concurrent',2048),Oracle1024=('Oracle',1024),Oracle2048=('Oracle',2048))


class Layer:
    """A continuous Six learner. The input remains pending until local feedback."""
    def __init__(self,fixed):
        self.banks = [six.Bank(keep) for keep in fixed]
        self.sorters = [base.Sorter() for _ in N]
        self.alarms = [None]*8
        self.trace = [[] for _ in N]
        self.stages,self.decisions = {},{}
        self.counts = self.scans = 0
        self.pending = None

    def predict(self,x):
        assert self.pending is None
        batch = [b.predict(x,2) for b in self.banks]
        self.pending = (x,batch)
        return [guess for guess,_ in batch]

    def feedback(self,bits):
        x,batch = self.pending
        activity = sum(x)
        t = len(self.trace[0])+1
        for j,b in enumerate(self.banks):
            _,entry = batch[j]
            if not bits[j] and not b.alerted:
                self.scans += 1
                if b.contradiction():
                    self.alarms[j] = dict(scene=t,seen=b.cells[b.lead].seen,leader=b.lead)
            report = b.feedback(bits[j])
            if self.sorters:
                self.sorters[j].observe(x,report,activity)
                self.counts += len(x)
            self.trace[j].append(entry)
        self.pending = None

    def revise(self,t):
        assert self.pending is None and t%128==0 and 0<t<=1920
        before = six.core.observe(self.banks)
        scores = [s.order() for s in self.sorters]
        if t==128:
            links = six.four.select('Adjusted',{},scores)
        else:
            plans = [six.prior.reserve(b,s['Adjusted'],'Support') for b,s in zip(self.banks,scores,strict=True)]
            links = [p[0] for p in plans]
            self.decisions[str(t)] = [p[1] for p in plans]
        for bank,keep in zip(self.banks,links,strict=True):
            bank.reopen(keep)
        if t==1920:
            self.sorters.clear()
        self.stages[str(t)] = dict(before=before,after=six.core.observe(self.banks),scores=scores,
                                   links=links,pairs=6,sender_bins=192 if self.sorters else 0)

    def record(self):
        budget = dict(peak=6,calls=sum(len(q[0]) for h in self.trace for q in h),
          counts=self.counts,sorts=8*len(self.stages),scans=self.scans,cleared_bins=0,cleared_pairs=0)
        assert budget['calls']==32768 and self.counts==368640 and len(self.stages)==15
        return dict(trace=self.trace,stages=self.stages,decisions=self.decisions,
                    end=six.core.observe(self.banks),alarms=self.alarms,budget=budget)


def correct(predicted,answers):
    return [a==b for a,b in zip(predicted,answers,strict=True)]


def step(layers,x,filler,mapping,bottom,target):
    low,top,oracle = layers
    sent = low.predict(x)
    z = old.pack(mapping,sent,filler)
    reply = top.predict(z)
    truth = old.pack(mapping,bottom,filler)
    reference = oracle.predict(truth)
    # All guesses for this scene have already left their learners.
    low.feedback(correct(sent,bottom))
    top.feedback(correct(reply,target))
    oracle.feedback(correct(reference,target))
    return z,truth


def simultaneous(inputs,initial,upper,mapping):
    start = process_time()
    assert not six.Cell.live
    six.Cell.peak = six.Cell.created = 0
    layers = [Layer(slots) for slots in (initial,upper,upper)]
    practice = {k:[] for k in ('Lower','Concurrent','Oracle')}
    for t,(x,filler,bottom,target) in enumerate(inputs,1):
        a,b = step(layers,x,filler,mapping,bottom,target)
        for name,z,y in [('Lower',x,bottom),('Concurrent',a,target),('Oracle',b,target)]:
            practice[name].append((z,y))
        if t%128==0 and t<2048:
            for layer in layers:
                layer.revise(t)
    assert six.Cell.peak==144
    records = {name:layer.record() for name,layer in zip(practice,layers,strict=True)}
    return records,practice,dict(seconds=process_time()-start,peak=six.Cell.peak,created=six.Cell.created)


def state(rec,t):
    return (rec['end'] if t==len(rec['trace'][0]) else rec['stages'][str(t)]['before'])['leaders']


def frozen(leaders):
    return [(k,table) for k,table,*_ in leaders]


def probes(scenes,layout,mapping,leaders):
    result = []
    for x,_,noise in scenes:
        actual = old.relations([x[i] for i in layout[:8]],1)
        messages = actual if leaders is None else old.send(frozen(leaders),x)
        result.append((old.pack(mapping,messages,noise),old.relations(actual,2)))
    return result


def path(slots,span,j):
    return tuple(sorted((slots[j],slots[(j+span)%8])))


def inspect(rec,rows,live,slots,span,initial):
    """Recount only reports from paid checks of the intended pair, until eviction."""
    size = len(rows)
    cells = []
    for j in N:
        pair = path(slots,span,j)
        k = base.INDEX[pair]
        items = []
        ballot = None
        for lo in range(0,size,128):
            links = initial[j] if not lo else rec['stages'][str(lo)]['links'][j]
            if not set(pair)<=set(links):
                ballot = None
            elif ballot is None:
                ballot = base.Local(True)
            errors = bad = 0
            for t in range(lo,lo+128):
                x,y = rows[t]
                errors += live[j][t][0]
                bad += int((x[pair[0]]^x[pair[1]])!=y[j])
                if k in rec['trace'][j][t][0]:
                    assert ballot is not None
                    ballot.retired = None
                    ballot.teach(base.patch(x,k),y[j])
            votes = None
            if ballot is not None:
                votes = dict(age=ballot.seen,wrong=sum(bins[int(a==b)] for bins,(a,b) in
                      zip(ballot.counts,((0,0),(0,1),(1,0),(1,1)),strict=True)),
                      loss=ballot.minimum(),table=ballot.entries(),demoted=bool(ballot.retired))
            leader = state(rec,lo+128)[j]
            items.append(dict(errors=errors,bad=bad,votes=votes,leader=leader[0],table=leader[1],
                              exact=leader[:2]==[k,'0110']))
        cells.append(dict(pair=list(pair),blocks=items))
    return cells


def profile(name,rec,practice,data,layout,mapping,initial,records):
    bottom = name in ('Bottom','Lower')
    rows = practice[name]
    live = old.events(rec,rows)
    cells = inspect(rec,rows,live,layout if bottom else mapping,1 if bottom else 2,initial)
    blocks = []
    for t in range(128,len(rows)+1,128):
        leaders = state(rec,t)
        if bottom:
            test = [(x,old.relations([x[i] for i in layout[:8]],1)) for x,_,_ in data['recipient']]
        else:
            low = None if name=='Oracle' else state(records['Bottom' if name=='Learned' else 'Lower'],
                                                   1024 if name=='Learned' else t)
            test = probes(data['recipient'],layout,mapping,low)
        answers = [[base.answers(x,y[j],leader) for x,y in test] for j,leader in enumerate(leaders)]
        n = t//128-1
        for j,events in enumerate(answers):
            cells[j]['blocks'][n]['test'] = sum(c[0] for c in events)
        blocks.append(dict(t=t,live=base.totals([z for h in live for z in h[t-128:t]]),
                         test=base.totals([z for h in answers for z in h])))
    return dict(receivers=cells,blocks=blocks),live


def endpoint(key,records,data,layout,mapping,profiles,events):
    name,t = POINTS[key]
    low = 'Bottom' if name=='Learned' else 'Lower' if name=='Concurrent' else None
    leaders = state(records[name],t)
    bottom = state(records[low],t) if low else None
    a,b = [probes(data[k],layout,mapping,bottom) for k in ('recipient','donor')]
    evidence,detail = old.intervention(frozen(leaders),a,b,mapping)
    swaps = {k:sum(q[k] for q in detail) for k in detail[0]}
    def exact(layer,j):
        return profiles[layer]['receivers'][j]['blocks'][t//128-1]['exact']
    paths = [exact(name,j) and (not low or (exact(low,j) and exact(low,(j+2)%8))) for j in N]
    final = [base.answers(x,y[j],leaders[j]) for j in N for x,y in a]
    late = [v for h in events[name] for v in h[t-512:t]]
    result = dict(late=base.totals(late),final=base.totals(final),swaps=swaps,receivers=detail,paths=paths,
                  bottom=sum(exact(low,j) for j in N) if low else None)
    assert result['final']==profiles[name]['blocks'][t//128-1]['test']
    return result,evidence,late,final


def decide(results):
    checks = {}
    for key,s in results.items():
        change = s['swaps']
        checks[key] = dict(late=5*s['late']['errors']<=4096,final=100*s['final']['errors']<=15*4096,
                      enough=change['conflicts']>=1800,switch=5*change['joint']>=4*change['conflicts'],
                      noise=10*change['noise_flips']<=4096,exact=sum(s['paths'])>=6,
                      lower=s['bottom'] is None or s['bottom']>=7)
    clocks = {}
    for t in ('1024','2048'):
        concurrent = 'Concurrent'+t
        refs = ['Staged','Oracle'+t]
        valid = all(all(checks[r].values()) for r in refs)
        close = all(10*(results[concurrent][k]['errors']-results[r][k]['errors'])<=4096
                    for k in ('final','late') for r in refs)
        clocks[t] = dict(references=valid,close=close,passed=valid and close and all(checks[concurrent].values()))
    return dict(checks=checks,clocks=clocks)


def run(seed):
    cfg = six.four.setup(seed)
    layout,initial = cfg['layout'],cfg['fixed']
    mapping = Random(f'message-slots-{seed}').sample(range(24),24)
    upper = six.four.setup(f'top-{seed}')['fixed']
    first = six.c70.examples(seed,layout,'Static')
    data = old.scenes(seed,first)
    rng = Random(f'concurrent-fill-{seed}')
    extras = [[rng.randrange(2) for _ in range(16)] for _ in first]
    inputs = [(x,z,y,old.relations(y,2)) for (x,y),z in zip(first,extras,strict=True)]
    for x,_,z in data['practice']:
        y = old.relations([x[i] for i in layout[:8]],1)
        inputs.append((x,z,y,old.relations(y,2)))
    assert {tuple(v[0]) for v in inputs}.isdisjoint(tuple(x) for k in ('recipient','donor') for x,_,_ in data[k])
    records,costs = {},{}
    records['Bottom'],costs['Bottom'] = six.train('Six',first,initial)
    bottom = state(records['Bottom'],1024)
    second = probes(data['practice'],layout,mapping,bottom)
    records['Learned'],costs['Learned'] = six.train('Six',second,upper)
    stream,practice,costs['simultaneous'] = simultaneous(inputs,initial,upper,mapping)
    records.update(stream)
    practice.update(Bottom=first,Learned=second)
    assert records['Bottom']['trace']==[h[:1024] for h in records['Lower']['trace']]
    assert records['Bottom']['end']==records['Lower']['stages']['1024']['before']
    profiles,events = {},{}
    for name,rec in records.items():
        fixed = initial if name in ('Bottom','Lower') else upper
        profiles[name],events[name] = profile(name,rec,practice,data,layout,mapping,fixed,records)
    endpoints,swaps,late,final = {},{},{},{}
    for key in POINTS:
        endpoints[key],swaps[key],late[key],final[key] = endpoint(key,records,data,layout,mapping,profiles,events)
    contrasts = {}
    for a,b in [('Concurrent2048','Staged'),('Concurrent1024','Oracle1024'),('Concurrent2048','Oracle2048')]:
        contrasts[a+'-'+b] = dict(late=old.overlap(late[a],late[b]),strict=old.overlap(late[a],late[b],True),
                                   final=old.overlap(final[a],final[b]))
    agreement = [sum(a[i]==b[i] for a,b in zip([x for x,_ in second],[x for x,_ in practice['Concurrent'][1024:]],strict=True))
                 for i in mapping[:8]]
    summary = dict(profiles=profiles,endpoints=endpoints,comparisons=contrasts,
                   agreement=agreement,decision=decide(endpoints))
    sources = {k:[base.bits(x+z+n) for x,z,n in vals] for k,vals in data.items()}
    before = [base.bits(old.send(frozen(bottom),x)) for x,_,_ in data['recipient']]
    evidence = dict(layout=layout,mapping=mapping,initial=initial,upper=upper,lower=base.encode(first),
        sources=sources,before=before,extras=list(map(base.bits,extras)),records=records,swaps=swaps,
        messages=base.encode(practice['Concurrent']))
    return summary,evidence,costs


def anchors(folder,summary,evidence):
    for stem,digest in PINS.items():
        blob = (folder/(stem+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==digest
        past = json.loads(blob)
        for key in ('7401','7402'):
            if stem=='summary':
                assert summary[key]['endpoints']['Staged']['swaps']==past[key]['stats']['Learned']['swaps']
            else:
                for k in ('layout','initial','mapping','upper','lower','before','sources'):
                    assert evidence[key][k]==past[key][k]
                for k in ('Bottom','Learned'):
                    assert evidence[key]['records'][k]==past[key]['records'][k]
                assert evidence[key]['swaps']['Staged']==past[key]['swaps']['Learned']


def viewer(summary,evidence):
    data = {k:dict(report=v,mapping=evidence[k]['mapping'],layout=evidence[k]['layout']) for k,v in summary.items()}
    return Path(__file__).with_suffix('.html.in').read_text().replace('@DATA@',base.data(data))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    old.check_routes()
    summary,evidence,resources = {},{},{}
    for seed in SEEDS:
        key = str(seed)
        summary[key],evidence[key],resources[key] = run(seed)
        print(key,summary[key]['decision']['clocks'],flush=True)
    anchors(args.base,summary,evidence)
    files = {'summary.json':base.data(summary),'evidence.json':base.data(evidence),
             'resources.json':base.data(resources),'comparison.html':viewer(summary,evidence)}
    args.out.mkdir(parents=True)
    lines = []
    for name,value in files.items():
        blob = (value+'\n').encode()
        (args.out/name).write_bytes(blob)
        lines.append(f'{sha256(blob).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(lines))
    print('Matched C74 staged histories, stimuli and interventions')


if __name__=='__main__':
    main()

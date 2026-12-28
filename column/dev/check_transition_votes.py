"""C85 self-review. Replay transitions from pattern histograms and oriented truth tables."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import check_relative_messages as audit
from check_relative_messages import single,check,prev,forecasts,N,SEEDS


COUNTS = ('1','2','4')
ARMS = ('Integrated','Transitions')
PAIRS = check.PAIRS
FUNCTIONS = prev.audit.RULES


def regenerate(seed,prior,reference,saved):
    layout,signs,initial,_,original = audit.regenerate(seed,prior,reference['stream'])
    walks = {'1':original[:1024]}
    def row(x,noise):
        y = [(x[layout[j]]+x[layout[(j+1)%8]]+signs[j])%2 for j in N]
        return x,noise,y,[int(y[j]!=y[(j+2)%8]) for j in N]
    assert set(saved['walks'])==set(COUNTS)
    blocked = {tuple(map(int,r[:24])) for r in prior['lower']}
    blocked.update(tuple(map(int,r[d:d+24])) for batch in prior['sources'].values() for r in batch for d in (0,24))
    for k in COUNTS:
        if k!='1':
            draws = Random('transitions-'+k+'-'+seed)
            walks[k] = [original[0]]
            for t in range(1,1024):
                positions = set(draws.sample(range(24),int(k)))
                x = [int(bit!=(i in positions)) for i,bit in enumerate(walks[k][-1][0])]
                walks[k].append(row(x,original[t][1]))
        prior_x = None
        for (x,z,_,_),line in zip(walks[k],saved['walks'][k]['rows'],strict=True):
            assert list(map(int,line))==x+z
            assert prior_x is None or sum(a!=b for a,b in zip(x,prior_x,strict=True))==int(k)
            blocked.add(tuple(x))
            prior_x = x
    gen = Random('transition-probes-'+seed)
    assert len(saved['probes'])==1024
    probes = []
    for entry in saved['probes']:
        x = tuple(gen.randrange(2) for _ in range(24))
        while x in blocked:
            x = tuple(gen.randrange(2) for _ in range(24))
        blocked.add(x)
        extra = [gen.randrange(2) for _ in range(16)]
        assert list(x)+extra==list(map(int,entry))
        probes.append(row(list(x),extra))
    return layout,signs,initial,walks,probes


def pattern(x,k):
    a,b = PAIRS[k]
    return 2*x[a]+x[b]


class Histogram:
    def __init__(self,k,first):
        self.start = pattern(first,k)
        self.bank = Counter()
        self.observed = set()
        self.credit = 0
        self.solve()

    def solve(self):
        def error(f):
            return sum(n for (a,b,t),n in self.bank.items() if (f[a]!=f[b])!=t)
        costs = {f:error(f) for f in FUNCTIONS}
        self.costs = [costs[f] for f in FUNCTIONS if f[0]==0]
        self.minimum = min(costs.values())
        winners = [f for f,v in costs.items() if v==self.minimum and f[self.start]==0]
        self.vote = ''.join(str(min(col)) if max(col)==min(col) else '.' for col in zip(*winners,strict=True))
        self.age = self.bank.total()
        self.safe = len(self.observed)==4 and self.minimum==0 and '.' not in self.vote

    @property
    def rank(self):
        return self.minimum<3+self.age//32,self.credit>=0,4-self.vote.count('.'),self.age

    def append(self,prior,now,toggle):
        before = self.minimum
        self.observed.update((prior,now))
        self.bank[prior,now,toggle] += 1
        self.solve()
        self.credit = sorted([-16,self.credit+(1 if self.minimum==before else -16),16])[1]

    def entry(self,k):
        return (k,self.start,self.costs,sum(2**j for j in self.observed),self.vote,
                self.age,not self.rank[0],self.credit,self.rank)


def replay(log,initial,rows,delta):
    frontier = {k:Histogram(k,rows[0]) for k in check.bank_ids(initial)}
    allocated = 6
    def decision():
        k = max(frontier,key=lambda i:(frontier[i].rank,-i))
        h = frontier[k]
        return [k,h.vote,not h.rank[0],0]
    def digest():
        entries = [frontier[k].entry(k) for k in sorted(frontier)]
        return sha256(json.dumps(entries,separators=(',',':')).encode()).hexdigest()
    assert len(log['trace'])==len(rows)==len(delta)==1024 and len(log['blocks'])==8
    for t,(x,toggle,actual) in enumerate(zip(rows,delta,log['trace'],strict=True)):
        chosen,*state = decision()
        alt = min((v.age,i) for i,v in frontier.items() if i!=chosen)[1]
        assert actual==[[chosen,alt],*state]
        for i in (chosen,alt):
            frontier[i].append(pattern(rows[max(t-1,0)],i),pattern(x,i),toggle)
        if (t+1)%128:
            continue
        block = log['blocks'][t//128]
        q = decision()
        leader = frontier[q[0]]
        assert block['state']==q and block['seen']==leader.age and block['digest']==digest()
        assert block['ready']==(leader.safe and leader.age>=32)
        change = block['revision']
        if t==1023:
            assert change is None
            continue
        co = [sum(rows[h-1][i]!=rows[h][i] for h in range(1,t+1) if delta[h]) for i in range(24)]
        order = sorted(range(24),key=lambda i:(-co[i],i))
        locked = set(PAIRS[q[0]]) if leader.safe and t>=255 else set()
        if t==127:
            assert change['decision'] is None
        else:
            assert change['decision']==dict(seen=leader.age,errors=leader.minimum,supported=leader.safe,
                reserved=leader.safe,override=bool(locked-set(order[:4])))
        new = sorted(sorted(order,key=lambda i:i not in locked)[:4])
        assert change['links']==new and change['scores']==dict(cochanges=co)
        keep = check.bank_ids(new)
        allocated += len(set(keep)-frontier.keys())
        frontier = {k:frontier[k] if k in frontier else Histogram(k,rows[0]) for k in keep}
        assert change['digest']==digest()
    return decision(),allocated


def refit(k,paid,rows,toggles):
    absolute = prev.Ballot()
    paired = Histogram(k,rows[0])
    for t in paid:
        a,b = pattern(rows[max(0,t-1)],k),pattern(rows[t],k)
        absolute.update(b,rows[t][-1])
        paired.append(a,b,toggles[t])
    return dict(Integrated=absolute.votes(),Transitions=paired.vote,errors=[min(absolute.costs),paired.minimum])


def inspect(arm,rec,practice,tests,top,mapping,initial,layout,signs,components):
    first = practice[0][2]
    packets = audit.rounds(mapping,first)
    assert rec['rounds']==packets
    offsets = [v[1] for v in packets[-1]]
    inverse = [mapping.index(i) for i in range(24)]
    assert len(rec['logs'])==8 and len(practice)==1024
    assert all(len(rec[k])==1024 for k in ('sent','upper','reports','broadcast','toggles'))
    changes = [[] for _ in N]
    observed = [[] for _ in N]
    totals = [Counter(extras=0,omitted=0,drift=0,errors=0,ties=0) for _ in N]
    blocks = [0]*8
    for t,(x,extra,y,z) in enumerate(practice):
        lead = [log['trace'][t] for log in rec['logs']]
        raw = forecasts([[pair[0],*rest] for pair,*rest in lead],x)
        msg = [int(raw[j]!=offsets[j]) if t else raw[j] for j in N]
        output = forecasts(top,[(msg+extra)[h] for h in inverse])
        correct = [int(a==b) for a,b in zip(z,output,strict=True)]
        blocks[t//128] += correct.count(0)
        bits = [int(z[j]!=practice[t-1][3][j]) if t else z[j] for j in N]
        for key,expected in zip(('sent','upper','reports','broadcast'),(msg,output,correct,bits),strict=True):
            assert list(map(int,rec[key][t]))==expected
        for j in N:
            flipped = int(t>0 and bits[j]+bits[(j-2)%8]==2)
            assert int(rec['toggles'][t][j])==flipped
            changes[j].append(flipped)
            label = sum(changes[j])%2
            observed[j].append(x+[label])
            effect = t>0 and y[j]!=practice[t-1][2][j]
            actual = int(y[j]!=first[j])
            totals[j].update(extras=int(flipped and not effect),omitted=int(effect and not flipped),
                drift=int(actual!=label),errors=int(raw[j]!=actual),
                ties=int(lead[j][1][pattern(x,lead[j][0][0])]=='.'))
    allocated = 0
    cells,final = [],[]
    delta = arm=='Transitions'
    for j,log in enumerate(rec['logs']):
        if delta:
            q,added = replay(log,initial[j],observed[j],changes[j])
        else:
            q,added = audit.replay(log,initial[j],observed[j],False)
        allocated += added
        final.append(q)
        target = sorted([layout[j],layout[(j+1)%8]])
        goal = ''.join(str((a+b+signs[j]+first[j])%2) for a in range(2) for b in range(2))
        true_pair = PAIRS.index(tuple(target))
        starts = [initial[j]]+[b['revision']['links'] for b in log['blocks'][:-1]]
        paid = [i for i,(checked,*_) in enumerate(log['trace']) if true_pair in checked]
        listing = []
        first_time = 0
        for b,(links,h) in enumerate(zip(starts,log['blocks'],strict=True)):
            present = all(i in links for i in target)
            if not present:
                first_time = 128*(b+1)
            p,table = h['state'][:2]
            listing.append(dict(present=present,checks=sum(i//128==b for i in paid),
               retained=sum(first_time<=i<128*(b+1) for i in paid),
               pair=list(PAIRS[p]),table=table,seen=h['seen'],ready=h['ready'],exact=p==true_pair and table==goal))
        diagnosis = None
        if listing[-1]['present']:
            recent = [t for t in paid if t>=first_time]
            diagnosis = refit(true_pair,recent,observed[j],changes[j])
            diagnosis.update(chosen=q[0]==true_pair,checks=len(recent))
            if diagnosis['chosen']:
                assert diagnosis[arm]==q[1]
        m = totals[j]
        cells.append(dict(m,blocks=listing,goal=goal,target=target,refit=diagnosis,toggles=m['extras']+m['omitted'],
                          false_checks=sum(u['ready'] and not u['exact'] for u in listing)))
    costs = dict(lower=16384,upper=8192,observations=196608,sorts=56,readiness=64,support=48,
        peak=48,created=allocated,extra_previous=16384*delta,initial_patterns=allocated*delta,
        delta_tests=81920*delta,reports=8192,broadcasts=16384,packets=32,packet_bits=192,closure=16)
    assert rec['costs']==costs
    frozen = audit.test_scores(tests,final,top,mapping,signs,layout,components,offsets,rec['swaps'])
    return dict(cells=cells,blocks=blocks,costs=costs,frozen=frozen)


def verify(seed,prior,reference,layout,saved,resources):
    old = str(int(seed)-400)
    top = single.prepare(old,prior)[8:]
    mapping = prior['mapping']
    for j,state in enumerate(top):
        assert state[1]=='0110' and set(PAIRS[state[0]])=={mapping[j],mapping[(j+2)%8]}
    order,signs,initial,walks,probes = regenerate(seed,prior,reference,saved)
    rings = [list(range(i,8,2)) for i in (0,1)]
    rings.sort(key=lambda r:min(mapping[j] for j in r))
    packets = audit.rounds(mapping,walks['1'][0][2])
    assert set(resources)==set(COUNTS)
    stats = {}
    totals = Counter()
    for k in COUNTS:
        stats[k] = {}
        records = saved['walks'][k]['records']
        assert set(resources[k])==set(records)==set(ARMS)
        for arm in ARMS:
            rec = records[arm]
            if k=='1' and arm=='Integrated':
                for part in ('broadcast','logs','rounds'):
                    assert rec[part]==reference['records']['Change'][part]
            m = resources[k][arm]
            assert 0<m['seconds']<float('inf') and len(m['bytes'])==8 and min(m['bytes'])>0
            stats[k][arm] = inspect(arm,rec,walks[k],probes,top,mapping,initial,order,signs,rings)
            totals.update(reports=8192,checks=16384,returns=16384,packets=32,closure=16,probes=20480)
    assert layout==dict(base=int(old),prior=prior['records']['Ready']['costs'],layout=order,
        initial=initial,signs=signs,mapping=mapping,top=top,components=rings,rounds=packets,stats=stats)
    return totals


def report(layouts):
    decision = {}
    for count in COUNTS:
        checks = {}
        for seed,x in layouts.items():
            row = dict(live=0,late=0,frozen=0,rules=0)
            for sign,arm in zip((1,-1),ARMS,strict=True):
                u = x['stats'][count][arm]
                f = u['frozen']
                p = f['swaps']
                late = u['blocks'][6]+u['blocks'][7]
                row['live'] += sign*sum(u['blocks'])
                row['late'] += sign*late
                row['frozen'] += sign*f['test']
                row['rules'] -= sign*f['exact']
                acceptable = all([f['exact']>=7,f['paths'].count(False)<=2,f['lower']<=409,f['test']<=409,
                    p['conflicts']>=1800,p['joint']>=p['conflicts']-p['conflicts']//5,p['noise_flips']<=409])
                row[arm] = dict(transfer=acceptable,useful=acceptable and late<=409)
            checks[seed] = row
        def credit(name,*guards):
            if any(c[name]<0 for c in checks.values()) or sum(c[name]>0 for c in checks.values())<3:
                return False
            return all(sum(r[g] for r in checks.values())>=0 for g in guards)
        decision[count] = dict(checks=checks,practical=credit('live','late','frozen'),frozen=credit('frozen','rules'))
    return decision


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base','prior','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    starts = single.anchors(args.base)
    assert sha256((args.prior/'summary.json').read_bytes()).hexdigest()==(
        '0145bb300d4a869438ba3bc9a7ce01b01b636685693a5d256e8a39d8d954fd6c')
    blob = (args.prior/'evidence.json').read_bytes()
    assert sha256(blob).hexdigest()=='d7cb74e8c701dc3183a134c6a8fb811479b3df0443c45f99da92827afb7e3f2c'
    references = json.loads(blob)
    output = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        digest,name = line.split()
        assert name in ('summary.json','resources.json','evidence.json','comparison.html') and name not in output
        raw = (args.out/name).read_bytes()
        assert sha256(raw).hexdigest()==digest
        output[name] = json.loads(raw) if name.endswith('.json') else raw.decode()
    saved,summary,cpu = [output[key+'.json'] for key in ('evidence','summary','resources')]
    assert summary==json.JSONDecoder().raw_decode(output['comparison.html'].split('const DATA=',1)[1])[0]
    layouts = summary['layouts']
    assert set(saved)==set(layouts)==set(cpu)==set(SEEDS)
    totals = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(verify,s,starts[str(int(s)-400)],references[s],layouts[s],saved[s],cpu[s]) for s in SEEDS]
        for s,job in zip(SEEDS,jobs,strict=True):
            totals.update(job.result())
            print(s,'verified',flush=True)
    assert report(layouts)==summary['decision']
    print('Checked pinned starts, C84 reference, walks, transitions, signs, access, leadership, refits,',
          'transfer, decision thresholds, hashes and viewer data',dict(totals))


if __name__=='__main__':
    main()

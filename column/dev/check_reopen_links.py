"""C68 self-review. Rebuild each learner with explicit Boolean losses and margins."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import check_single_partner as previous
from check_single_partner import old, audit

PINS = {'summary':'0019cc09bb9dedfdc35c87cd00033fb7bf7445e84c8241ff7a43af9cace4ad9b',
        'evidence':'e504e4c78bcdec40a815f81a26337c1c1f2613b35d1d91037e58a0e005f854a3'}
SEEDS = (6501,6502,6601,6602,6801,6802)
ARMS = ('Cumulative','Permanent','Window','Raw','Open')
DATES = (128,256,384,512)


class Ballot:
    def __init__(self):
        self.hist = Counter()
        self.margin = [0]*4
        self.age = self.reserve = 0
        self.costs = [0]*10
        self.priority = True,True,0,0

    def votes(self):
        return ''.join('1' if n>0 else '0' if n<0 else '.' for n in self.margin)

    def update(self, bit, answer):
        prior = min(self.costs)
        self.hist[bit,answer] += 1
        self.margin[bit] += 2*answer-1
        self.age += 1
        for k,rule in enumerate(audit.RULES):
            self.costs[k] += rule[bit]!=answer
        loss = min(self.costs)
        change = -16 if loss>prior else 1
        self.reserve = max(-16,min(16,self.reserve+change))
        self.priority = (loss<3+self.age//32,self.reserve>=0,4-self.margin.count(0),self.age)

    def record(self, idx):
        bins = [[self.hist[h,0],self.hist[h,1]] for h in range(4)]
        return [idx,bins,self.votes(),self.age,not self.priority[0],self.reserve,self.priority]


def check_state(bank, j, majority, saved):
    lead = max(bank,key=lambda k:bank[k].priority)
    state = [lead,bank[lead].votes(),not bank[lead].priority[0],int(majority>0)]
    assert state==saved['leaders'][j]
    encoded = json.dumps([c.record(k) for k,c in bank.items()],separators=(',',':')).encode()
    assert sha256(encoded).hexdigest()==saved['digests'][j]


def ranking(rows,j):
    strata = [[[],[]] for _ in range(24)]
    for r in rows:
        for i,b in enumerate(r[:24]):
            high = (r[:i]+r[i+1:24]).count(1)>=12
            strata[i][high].append((b,r[j+24]))
    return dict(Raw=[audit.covariance(a+b) for a,b in strata],
                Adjusted=[audit.covariance(a)+audit.covariance(b) for a,b in strata])


def reconstruct(rec,rows,j,arm):
    bank = {k:Ballot() for k in range(276)}
    majority = 0
    errors = []
    assert len(rec['trace'][j])==640
    for t,row in enumerate(rows,1):
        lead = max(bank,key=lambda k:bank[k].priority)
        second = min((k for k in bank if k!=lead),key=lambda i:bank[i].age)
        votes = bank[lead].votes()
        state = [lead,votes,not bank[lead].priority[0],int(majority>0)]
        assert rec['trace'][j][t-1]==[[lead,second],*state[1:]],(j,arm,t)
        errors.append(audit.score(state,row,j))
        y = row[24+j]
        majority += 2*y-1
        for k in (lead,second):
            i,h = audit.PAIRS[k]
            bank[k].update(2*row[i]+row[h],y)
        if t in DATES:
            step = rec['stages'][str(t)]
            check_state(bank,j,majority,step['before'])
            scores = ranking(rows[t-128:t] if arm=='Window' else rows[:t],j)
            assert scores==step['scores'][j]
            if arm=='Open':
                keep = list(range(24))
            elif arm=='Permanent' and t>128:
                keep = rec['stages']['128']['links'][j]
            else:
                values = scores['Raw' if arm=='Raw' and t!=128 else 'Adjusted']
                keep = sorted(sorted(range(24),key=lambda i:(-values[i],i))[:4])
            assert keep==step['links'][j]
            bank = {k:bank[k] if k in bank else Ballot()
                    for k,(a,b) in enumerate(audit.PAIRS) if a in keep and b in keep}
            assert len(bank)==step['pairs']==(276 if arm=='Open' else 6)
            assert step['sender_bins']==(0 if t==512 else 192)
            check_state(bank,j,majority,step['after'])
    check_state(bank,j,majority,rec['end'])
    return errors


def transition(record, layout, j, n):
    pair = tuple(sorted((layout[j],layout[(j+1)%8])))
    idx = audit.PAIRS.index(pair)
    key = [idx,'0110']
    stage = record['stages'][str(n)]
    next_state = record['stages'][str(n+128)]['before'] if n<512 else record['end']
    checks, solved = [], []
    before = stage['before']['leaders'][j][:2]==key
    for k,(active,votes,*_) in enumerate(record['trace'][j][n:n+128]):
        if idx in active:
            checks.append(k+1)
        if [active[0],votes]==key:
            solved.append(k)
    if next_state['leaders'][j][:2]==key:
        solved.append(128)
    stable = None
    for k in range(128,-1,-1):
        if k not in solved:
            break
        stable = k
    return dict(available=all(i in stage['links'][j] for i in pair),before=before,
        immediate=0 in solved,end=128 in solved,checks=len(checks),first_check=checks[0] if checks else None,
        first=solved[0] if solved else None,stable=stable)


def trial(params):
    name,ev,summary = params
    seed,task = name.split('-')
    hidden = task=='Hidden'
    layout = old.config(seed)['layout']
    assert layout==ev['layout']
    rows = previous.independent(seed,layout,hidden,ev['training'])
    tests = old.stream(seed,task,layout,ev['test'],'broken_fair')
    assert set(ev['records'])==set(summary['stats'])==set(ARMS)
    counts, forecasts = Counter(), {}
    for arm in ARMS:
        record = ev['records'][arm]
        assert record['budget']==dict(counts=98304,sorts=32,peak=276,calls=10240)
        assert set(record['stages'])==set(map(str,DATES))
        stats = summary['stats'][arm]
        live = [reconstruct(record,rows,j,arm) for j in range(8)]
        counts['calls'] += 10240
        counts['live'] += 5120
        checkpoints = {'640':record['end']}
        for w,stage in record['stages'].items():
            checkpoints.update({w+'-'+side:stage[side] for side in ('before','after')})
        assert checkpoints.keys()==stats['frozen'].keys()
        frozen = {}
        for key,item in checkpoints.items():
            block = [audit.score(state,r,j) for j,state in enumerate(item['leaders']) for r in tests]
            audit.check_totals(stats['frozen'][key],block)
            frozen[key] = block
            counts['frozen'] += len(block)
        for j in range(8):
            detail = stats['receivers'][j]
            assert detail['errors']==[sum(v[0] for v in live[j][w:w+128]) for w in range(0,640,128)]
            assert detail['frozen']=={k:sum(x[0] for x in v[j*256:(j+1)*256]) for k,v in frozen.items()}
            assert detail['access']==([] if hidden else [transition(record,layout,j,t) for t in DATES])
        for i in range(5):
            audit.check_totals(stats['blocks'][i],[v for h in live for v in h[i*128:(i+1)*128]])
        late = [v for h in live for v in h[384:]]
        audit.check_totals(stats['late'],late)
        audit.check_totals(stats['lifetime'],[v for h in live for v in h])
        forecasts[arm] = dict(late=late,final=frozen['640'])
    for arm in ARMS[1:]:
        for key in ('late','strict','final'):
            period = 'late' if key=='strict' else key
            discordance = Counter((a[0],b[0]) for a,b in
                zip(forecasts['Cumulative'][period],forecasts[arm][period],strict=True)
                if key!='strict' or not (a[1] or b[1]))
            a,b,c = discordance[0,1],discordance[1,0],discordance[1,1]
            expected = dict(n=discordance.total(),current=b+c,other=a+c,saved=a,lost=b)
            assert summary['comparisons'][arm][key]==expected
    return counts


def decision(cases):
    results = {}
    for label,seeds in [('earlier',SEEDS[:4]),('fresh',SEEDS[4:])]:
        def gaps(task,other):
            delta = Counter()
            for s in seeds:
                case = cases[f'{s}-{task}']
                for k,sign in [('Cumulative',1),(other,-1)]:
                    report = case['stats'][k]
                    delta['live']+=sign*report['late']['errors']
                    delta['final']+=sign*report['frozen']['640']['errors']
                    delta['life']+=sign*report['lifetime']['errors']
                strict = case['comparisons'][other]['strict']
                delta['strict']+=strict['current']-strict['other']
            return delta
        wins = {k:max(gaps('Independent',k).values())<0 for k in ARMS[1:]}
        hidden = all(max(gaps('Hidden',k).values())<0 for k in ARMS[1:-1])
        control = gaps('Independent','Open')
        safe = enough = True
        for s in seeds:
            stats = cases[f'{s}-Independent']['stats']
            a,b = stats['Cumulative'],stats['Permanent']
            safe &= a['late']['errors']<=b['late']['errors']
            safe &= a['frozen']['640']['errors']<=b['frozen']['640']['errors']
            enough &= sum(r['access'][3]['end'] for r in a['receivers'])>=6
        results[label] = dict(wins=wins,safe=safe,enough=enough,hidden=hidden,
                              matches_open=max(control[k] for k in ('live','life','final'))<=0)
    restricted = (not all(v['hidden'] for v in results.values()) and
                  all(v['safe'] and v['enough'] and all(v['wins'][k] for k in ARMS[1:-1])
                      for v in results.values()))
    return dict(blocks=results,restricted=restricted,
                replace_open=restricted and all(v['matches_open'] for v in results.values()))


def anchors(folder, evidence, scores):
    for key,digest in PINS.items():
        raw = (folder/(key+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==digest
        original = json.loads(raw)
        for seed,task in product(SEEDS[:4],('Independent','Hidden')):
            name = f'{seed}-{task}'
            sample = evidence[name]
            for arm,prev in (('Permanent','Adjusted'),('Open','Open')):
                rec = sample['records'][arm]
                if key=='evidence':
                    oldcase = original[name]
                    assert sample['layout']==oldcase['config']['layout']
                    assert sample['training']==oldcase['training']
                    assert sample['test']==oldcase['tests']['broken_fair']
                    historical = oldcase['records'][prev]
                    assert rec['trace']==historical['trace']
                    assert rec['stages']['128']['links']==historical['links']
                    assert rec['stages']['128']['scores']==historical['scores']
                    assert rec['stages']['384']['before']['leaders']==historical['snapshots']['384']
                    assert rec['end']['leaders']==historical['snapshots']['640']
                else:
                    oldcase = original['cases'][name]
                    current = scores[name]['stats'][arm]
                    ref = oldcase['stats'][prev]
                    assert current['late']==ref['broken']
                    for n,k in (('384-after','before'),('640','after')):
                        assert current['frozen'][n]==ref['probes'][k]['broken_fair']
                    for t,values in oldcase['progress'][prev]['frozen'].items():
                        n = t if t=='640' else t+'-after'
                        assert values==[r['frozen'][n] for r in current['receivers']]


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('base','out'):
        parser.add_argument('--'+flag,type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    files = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        digest,name = line.split()
        payload = (args.out/name).read_bytes()
        assert sha256(payload).hexdigest()==digest and name not in files
        files[name] = json.loads(payload) if name.endswith('.json') else None
    assert set(files)=={'evidence.json','summary.json','cpu.json','comparison.html'}
    report = files['summary.json']
    evidence, cases = files['evidence.json'], report['cases']
    required = {f'{s}-{k}' for s,k in product(SEEDS,('Independent','Hidden'))}
    assert set(cases)==set(evidence)==set(files['cpu.json'])==required
    for metrics in files['cpu.json'].values():
        assert set(metrics)==set(ARMS) and all(0<v<float('inf') for v in metrics.values())
    anchors(args.base,evidence,cases)
    counts = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        for c in pool.map(trial,[(k,v,cases[k]) for k,v in evidence.items()]):
            counts.update(c)
    assert decision(cases)==report['decision']
    print('Verified histories, eligibility, all resident ballots, predictions, costs and gates',dict(counts))
    print(report['decision'])


if __name__=='__main__':
    main()

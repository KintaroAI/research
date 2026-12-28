"""C66 self-review with independently regenerated data, signed scores and ballots."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from random import Random

import check_parity_links as old
from check_parity_links import audit

SEEDS = (6501,6502,6601,6602)
TASKS = ('Aligned','Independent','Hidden')
PINS = {'summary':'b1b4f0e48a414f0e1052ca11821458c12409117ed6328372578d12edc13a97b9',
        'evidence':'c6534bcf620ed8cf82ad309e23af0a71c6352add315c616417aee7e44a698113'}


def population():
    """Enumerate all 2^24 scenes by the count of the remaining 21 fair bits."""
    counts = {k:[[0]*4,[0]*4] for k in ('none','single','double','unrelated')}
    signed = pivotal = 0
    for x,y,z in product(range(2),repeat=3):
        for rest in range(22):
            multiplicity = math.comb(21,rest)
            groups = dict(none=z+rest>=12,single=y+z+rest>=12,
                          double=y+y+rest>=12,unrelated=x+y+rest>=12)
            for key,g in groups.items():
                sender = z if key=='unrelated' else x
                counts[key][g][2*sender+(x^y)] += multiplicity
            signed += (1-2*groups['single'])*(2*x-1)*(2*(x^y)-1)*multiplicity
            if rest+z==11:
                pivotal += multiplicity
    result = {k:sum(abs(a*d-b*c)/(a+b+c+d) for a,b,c,d in tabs)*128/2**24
              for k,tabs in counts.items()}
    assert signed*32/2**24 == result['single']
    return dict(result,pivotal=pivotal/2**24,sd=math.sqrt(8-8*(signed/2**24)**2))


def independent(seed, layout, hidden, lines):
    rng = Random('learn-'+seed)
    assert len(lines)==640
    result = []
    for line in lines:
        draw = [1-rng.randrange(32)//16 for _ in range(32)]
        values = [draw[layout.index(i)] for i in range(24)]
        ring = draw[24:] if hidden else draw[:8]
        y = [int(ring[i]!=ring[(i+1)%8]) for i in range(8)]
        assert list(map(int,line))==values+y
        result.append(values+y)
    return result


def diagnose(rows, j, order, scores):
    rank = sorted(range(24),key=lambda i:(-scores[i],i))
    pair = []
    for a,b in ((j,(j+1)%8),((j+1)%8,j)):
        i,h,w = order[a],order[b],order[b+8]
        groups = {k:[] for k in ('none','single','double')}
        contrast = pivotal = 0
        for r in rows[:128]:
            other = [r[k] for k in range(24) if k not in (i,h)]
            double = [r[k] for k in range(24) if k not in (i,w)] + [r[h]]
            groups['none'].append(other.count(1)>other.count(0))
            groups['single'].append(other.count(1)+r[h]>=12)
            groups['double'].append(double.count(1)>double.count(0))
            pivotal += other.count(0)==other.count(1)
            contrast += (1-2*groups['single'][-1])*(r[i]-.5)*(r[j+24]-.5)
        values = {key:sum(map(abs,old.strata(rows,j,i,g))) for key,g in groups.items()}
        assert scores[i]==values['single']
        pair.append(dict(sender=i,partner=h,rank=rank.index(i)+1,pivotal=pivotal,
                         contrast=contrast,**values))
    others = [scores[k] for k in rank if k not in (order[j],order[(j+1)%8])]
    return dict(pair=pair,mean_other=sum(others)/22,third_other=others[2],
                tie=scores[rank[3]]==scores[rank[4]])


def receiver(case, summary, rows, probes, order, j, task, width, progress):
    record = summary['receivers'][j]
    # Reuse the C32 recount, suppressing its AND-specific diagnostics.
    plain = dict(alias=None,recovery=None,retained=None,errors=record['errors'])
    calls, cost = audit.audit_receiver(case,dict(receivers=[plain]*8),rows,j,[],order,width,True)
    end = case['snapshots']['640'][j]
    def state(t):
        if t == 640:
            return end
        ids,*votes = case['trace'][j][t]
        return [ids[0],*votes]
    fair = probes['broken_fair']
    for t in (128,256,384,640):
        model = state(t)
        misses = sum(audit.score(model,r,j)[0] for r in fair)
        assert misses==progress['frozen'][str(t)][j]
    expected = dict(plain,fair=misses)
    settle = None
    if task!='Hidden':
        a,b = j,(j+1)%8
        target = tuple(sorted((order[a],order[b])))
        for t in range(640,127,-1):
            idx,rule,*_ = state(t)
            if audit.PAIRS[idx]!=target or rule!='0110':
                break
            settle = t-128
        expected['retained'] = set(target)<=set(case['links'][j])
        expected['recovery'] = None if settle is None else max(0,settle-256)
        if task=='Aligned':
            possible = {tuple(sorted((order[a+m],order[b+n]))) for m,n in ((0,8),(8,0),(8,8))}
            expected['alias'] = audit.PAIRS[state(384)[0]] in possible and state(384)[1]=='0110'
    assert progress['stable'][j]==settle and record==expected
    return calls,cost


def review(payload):
    name,item,summary = payload
    seed,task = name.split('-')
    cfg = old.config(seed)
    order = cfg['layout']
    assert item['config']==cfg
    if task=='Aligned':
        rows = old.stream(seed,'Fair',order,item['training'])
        keys = {'broken_fair','broken_rhythm','aligned_fair','aligned_rhythm'}
    else:
        rows = independent(seed,order,task=='Hidden',item['training'])
        keys = {'broken_fair'}
    assert set(item['tests'])==keys
    kind = 'Hidden' if task=='Hidden' else 'Fair'
    probes = {k:old.stream(seed,kind,order,v,k) for k,v in item['tests'].items()}
    ranks = []
    diagnostics = []
    for j in range(8):
        scores,aliased = old.scores(rows,order,j,[],True,task=='Aligned')
        ranks.append(scores)
        if task=='Aligned':
            diagnostics.append(aliased)
        if task=='Independent':
            diagnostics.append(diagnose(rows,j,order,scores['Adjusted']))
    assert diagnostics==summary['diagnostics']
    assert set(old.ARMS)==set(item['records'])==set(summary['stats'])==set(summary['progress'])
    count, late = Counter(), {}
    for arm in old.ARMS:
        rec = item['records'][arm]
        stats = summary['stats'][arm]
        progress = summary['progress'][arm]
        trains, total = [], 0
        names = ('Lag','Raw') if arm=='Lag' else ('Adjusted','Raw')
        assert rec['scores']==([] if arm=='Wide' else [{k:r[k] for k in names} for r in ranks])
        for j in range(8):
            if arm in ('Wide','Open'):
                active = list(range(24))
            elif arm=='Fixed':
                active = cfg['fixed'][j]
            else:
                receiver_id = cfg['permutation'][j] if arm=='Shuffled' else j
                values = ranks[receiver_id]['Adjusted' if arm=='Shuffled' else arm]
                active = sorted(sorted(range(24),key=lambda h:(-values[h],h))[:4])
            assert active==rec['links'][j]
            samples,cost = receiver(rec,stats,rows,probes,order,j,task,28 if arm=='Wide' else 2,progress)
            trains.append(samples)
            total += cost
        assert stats['messages']==total==(36864 if arm=='Wide' else 10240)
        count['messages'] += total
        for key,a,b in (('calibration',0,128),('acquire',128,384),('broken',384,640)):
            samples = [v for tr in trains for v in tr[a:b]]
            audit.check_totals(stats[key],samples)
            count['live'] += len(samples)
        late[arm] = samples
        for key,n in (('before','384'),('after','640')):
            for test,events in probes.items():
                answers = [audit.score(state,r,j) for j,state in enumerate(rec['snapshots'][n]) for r in events]
                audit.check_totals(stats['probes'][key][test],answers)
                count['frozen'] += len(answers)
        count['frozen'] += 2*256*8  # Additional fair probes at 128 and 256.
    old.compare(summary,late)
    return count


def decision(cases):
    def kept(name,arm):
        return sum(v['retained'] for v in cases[name]['stats'][arm]['receivers'])
    full, beats = True,dict.fromkeys(old.ARMS[1:],True)
    for s in SEEDS:
        name = f'{s}-Independent'
        full &= kept(name,'Adjusted')>=6 and kept(name,'Adjusted')>kept(name,'Raw')
        for arm in beats:
            tests = cases[name]['checks']['Adjusted'][arm]
            beats[arm] &= tests['live'] and tests['fair'] and tests['strict']
    blocks = {}
    for key,seeds in zip(('earlier','fresh'),(SEEDS[:2],SEEDS[2:])):
        delta = Counter()
        for s in seeds:
            name = f'{s}-Independent'
            aliased = f'{s}-Aligned'
            for p in cases[name]['diagnostics']:
                for x in p['pair']:
                    for k in ('none','single','double'):
                        delta[k]+=x[k]
            delta['original']+=sum(abs(x) for p in cases[aliased]['diagnostics']
                                   for op in p for x in op['signed']['Adjusted'])
            delta['extra']+=kept(aliased,'Adjusted')-kept(name,'Adjusted')
        def better(task):
            for control in ('Lag','Raw'):
                gap = Counter()
                for s in seeds:
                    name = f'{s}-{task}'
                    report = cases[name]
                    c = report['checks']['Adjusted'][control]
                    gap['strict'] += c['right']-c['left']
                    for arm,sign in ((control,1),('Adjusted',-1)):
                        if task!='Hidden':
                            gap['keep'] -= sign*kept(name,arm)
                        for r in report['stats'][arm]['receivers']:
                            gap['live'] += sign*r['errors']
                            gap['frozen'] += sign*r['fair']
                if min(gap.values())<=0:
                    return False
            return True
        multi = (delta['extra']>0 and delta['none']<delta['single']<min(delta['double'],delta['original']))
        blocks[key] = dict(directional=better('Independent'),hidden=better('Hidden'),multiplicity=multi)
    return dict(blocks=blocks,beats=beats,adopt=full and beats['Raw'],
                directional=all(b['directional'] for b in blocks.values()) and
                            any(not b['hidden'] for b in blocks.values()),
                multiplicity=all(b['multiplicity'] for b in blocks.values()))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    files = set()
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        digest,filename = line.split()
        files.add(filename)
        assert sha256((args.out/filename).read_bytes()).hexdigest()==digest
    assert files=={'summary.json','cpu.json','evidence.json','comparison.html'}
    evidence = json.loads((args.out/'evidence.json').read_bytes())
    summary = json.loads((args.out/'summary.json').read_bytes())
    cpu = json.loads((args.out/'cpu.json').read_bytes())
    assert summary['population']==population()
    cases = summary['cases']
    assert set(evidence)==set(cpu)==set(cases)=={f'{s}-{k}' for s,k in product(SEEDS,TASKS)}
    for k,values in cpu.items():
        assert set(values)==set(old.ARMS) and all(0<t<math.inf for t in values.values())
    for key,digest in PINS.items():
        raw = (args.base/(key+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==digest
        pinned = json.loads(raw)
        for s in SEEDS[:2]:
            name = f'{s}-Aligned'
            if key=='summary':
                assert {k:v for k,v in cases[name].items() if k!='progress'}==pinned['cases'][f'{s}-Fair']
            else:
                assert evidence[name]==pinned[f'{s}-Fair']
    totals = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        for count in pool.map(review,[(k,v,cases[k]) for k,v in evidence.items()]):
            totals.update(count)
    assert summary['decision']==decision(cases)
    print('C65 controls, independent scenes, population, rankings, calls, ballots and scores',dict(totals))
    print('Decisions verified',summary['decision'])


if __name__=='__main__':
    main()

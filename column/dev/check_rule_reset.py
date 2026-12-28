"""Independent recount of C70 with explicit truth-table losses. No learner imports."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path
from random import Random

from check_supported_pairs import (audit,old,Ballot,check_state,ranking,relist,PRIOR,FRESH)

ARMS = ('Support','Senders','Votes','Both')
TASKS = ('Static','Hidden','Changed')
DATES = (128,256,384,512,640,768,896)
PINS = {'summary':'ffe48e9444b5e139831d3090f8d358551790f1216bccbbea46f63accc1120d57',
        'evidence':'a8d802ff02c3108973b7c1a25248310b121f227ccba7993bc48f25f6e87495e2'}


def regenerate(seed,task,item):
    rng = Random('learn-'+seed)
    layout = old.config(seed)['layout']
    assert item['layout']==layout and len(item['training'])==1024
    rows = []
    for i,s in enumerate(item['training']):
        draw = [int(rng.randrange(32)<16) for _ in range(32)]
        ring = draw[24:] if task=='Hidden' else draw[:8]
        shift = int(task=='Changed' and i>=384)
        row = [draw[layout.index(k)] for k in range(24)]
        row.extend(int(ring[k%8]!=ring[(k+1)%8]) for k in range(shift,8+shift))
        assert row==list(map(int,s))
        rows.append(row)
    tests = old.stream(seed,task,layout,item['test'],'broken_fair')
    return layout,rows,tests


def replay(rec,rows,j,arm):
    bank = {i:Ballot() for i in range(276)}
    majority = start = scans = ballots = bins = 0
    alarm = None
    samples = []
    for i,(row,entry) in enumerate(zip(rows,rec['trace'][j],strict=True)):
        t = i+1
        lead = max(bank,key=lambda k:bank[k].priority)
        second = min((k for k in bank if k!=lead),key=lambda k:bank[k].age)
        top = bank[lead]
        state = [lead,top.votes(),not top.priority[0],int(majority>0)]
        assert entry==[[lead,second],*state[1:]]
        samples.append(audit.score(state,row,j))
        if samples[-1][0] and alarm is None:
            scans += 1
            rule = tuple(int(v>0) for v in top.margin)
            if (top.age>=32 and 0 not in top.margin and sum(map(abs,top.margin))==top.age and
                    rule in audit.RULES):
                alarm = dict(scene=t,seen=top.age,leader=lead)
                if arm=='Votes' or arm=='Both':
                    ballots = len(bank)
                    bank = {k:Ballot() for k in bank}
                if (arm=='Senders' or arm=='Both') and t<=896:
                    start,bins = i,192
        y = row[j+24]
        majority += 2*y-1
        for k in (lead,second):
            p,q = audit.PAIRS[k]
            bank[k].update(row[p]*2+row[q],y)
        if t in DATES:
            stage = rec['stages'][str(t)]
            check_state(bank,j,majority,stage['before'])
            values = ranking(rows[start:t],j)
            assert values==stage['scores'][j]
            decision = None if t==128 else rec['decisions'][str(t)][j]
            keep = relist(bank,values['Adjusted'],'Support',decision)
            assert keep==stage['links'][j]
            bank = {k:bank[k] if k in bank else Ballot() for k,(a,b) in enumerate(audit.PAIRS)
                    if a in keep and b in keep}
            assert len(bank)==stage['pairs']==6
            assert stage['sender_bins']==(0 if t==896 else 192)
            check_state(bank,j,majority,stage['after'])
    check_state(bank,j,majority,rec['end'])
    assert rec['alarms'][j]==alarm
    return samples,dict(scans=scans,cleared_pairs=ballots,cleared_bins=bins)


def access(rec,j,t,expected):
    idx = audit.PAIRS.index(tuple(sorted(expected)))
    stage = rec['stages'][str(t)]
    stop = rec['end'] if t==896 else rec['stages'][str(t+128)]['before']
    matches,calls = [],[]
    for u,(active,table,*_) in enumerate(rec['trace'][j][t:t+128]):
        if idx in active:
            calls.append(u+1)
        if active[0]==idx and table=='0110':
            matches.append(u)
    if stop['leaders'][j][:2]==[idx,'0110']:
        matches.append(128)
    stable = None
    for n in range(128,-1,-1):
        if n not in matches:
            break
        stable = n
    return dict(available=all(p in stage['links'][j] for p in expected),
                before=stage['before']['leaders'][j][:2]==[idx,'0110'],immediate=0 in matches,
                end=128 in matches,first=matches[0] if matches else None,stable=stable,
                checks=len(calls),first_check=calls[0] if calls else None)


def freeze(rec,stats,tests,key):
    states = {'1024':rec['end']}
    for n,stage in rec['stages'].items():
        if int(n)>=384 or key=='old':
            for side in ('before','after'):
                states[n+'-'+side] = stage[side]
    assert states.keys()==stats[key].keys()
    outcomes = {}
    for k,block in states.items():
        assert len(block['leaders'])==len(block['digests'])==8
        outcomes[k] = [audit.score(state,row,j) for j,state in enumerate(block['leaders']) for row in tests]
        audit.check_totals(stats[key][k],outcomes[k])
    for j,r in enumerate(stats['receivers']):
        assert r[key]=={k:sum(v[0] for v in samples[j*256:j*256+256]) for k,samples in outcomes.items()}
    return outcomes['1024'],sum(map(len,outcomes.values()))


def check_live(rec,stats,live,task,layout,rows):
    def flatten(a,b):
        return [item for seq in live for item in seq[a:b]]
    for key,a,b in [('first',384,640),('extra',640,1024),('post',384,1024),('lifetime',0,1024)]:
        audit.check_totals(stats[key],flatten(a,b))
    for n,block in enumerate(stats['blocks']):
        audit.check_totals(block,flatten(n*128,n*128+128))
    for j,r in enumerate(stats['receivers']):
        assert r['errors']==[sum(x[0] for x in live[j][k:k+128]) for k in range(0,1024,128)]
        shift = int(task=='Changed')
        pair = [layout[(j+shift)%8],layout[(j+shift+1)%8]]
        assert r['access']==([] if task=='Hidden' else [access(rec,j,t,pair) for t in DATES[2:]])
        if task!='Changed':
            assert r['conflicts']==[] and r['new']=={}
            continue
        a,b = layout[j],layout[(j+1)%8]
        wanted = audit.PAIRS.index(tuple(sorted((a,b))))
        for t,d in zip(DATES[2:],r['conflicts'],strict=True):
            stale,conflict = [],[]
            for i in range(t,t+128):
                ids,table,*_ = rec['trace'][j][i]
                if ids[0]==wanted and table=='0110':
                    stale.append(live[j][i][0])
                if rows[i][24+j]!=(rows[i][a]^rows[i][b]):
                    conflict.append(live[j][i][0])
            assert d==dict(stale=len(stale),stale_errors=sum(stale),disagree=len(conflict),errors=sum(conflict))
    return flatten(384,1024)


def trial(spec):
    name,item,summary = spec
    seed,task = name.split('-')
    layout,rows,tests = regenerate(seed,task,item)
    new = [r[:24]+[r[layout[(i+1)%8]]^r[layout[(i+2)%8]] for i in range(8)] for r in tests]
    assert set(item['records'])==set(summary['stats'])==set(ARMS)
    counts,errors = Counter(),{}
    for arm in ARMS:
        rec = item['records'][arm]
        stats = summary['stats'][arm]
        assert set(rec['stages'])==set(map(str,DATES))
        assert set(rec['decisions'])==set(map(str,DATES[1:]))
        assert len(stats['blocks'])==len(stats['receivers'])==len(rec['trace'])==len(rec['alarms'])==8
        assert rec['alarms']==item['records']['Support']['alarms']
        budget = Counter(dict(calls=16384,counts=172032,sorts=56,peak=276))
        live = []
        for j in range(8):
            samples,cost = replay(rec,rows,j,arm)
            live.append(samples)
            budget.update(cost)
        assert dict(budget)==rec['budget']
        counts.update(dict(live=8192,calls=16384,decisions=48))
        post = check_live(rec,stats,live,task,layout,rows)
        final,n = freeze(rec,stats,tests,'old')
        counts['frozen'] += n
        if task=='Changed':
            final,n = freeze(rec,stats,new,'new')
            counts['frozen'] += n
        else:
            assert stats['new']=={}
        errors[arm] = dict(post=post,final=final)
    assert len(summary['comparisons'])==6
    for b,a in combinations(ARMS,2):
        for k in ('post','final','strict'):
            key = k if k!='strict' else 'post'
            pairs = Counter((u[0],v[0]) for u,v in zip(errors[a][key],errors[b][key],strict=True)
                            if k!='strict' or not (u[1] or v[1]))
            gained,lost,both = pairs[0,1],pairs[1,0],pairs[1,1]
            assert summary['comparisons'][a+'-'+b][k]==dict(n=pairs.total(),saved=gained,lost=lost,
                                                             current=lost+both,other=gained+both)
    return counts


def decision(cases,evidence):
    blocks = {}
    for k,seeds in [('earlier',PRIOR),('fresh',FRESH)]:
        false = 0
        for s,task in product(seeds,TASKS):
            for alarm in evidence[f'{s}-{task}']['records']['Support']['alarms']:
                if alarm and (alarm['scene']<=384 or task in ('Hidden','Static')):
                    false += 1
        rows = [cases[f'{seed}-Changed'] for seed in seeds]
        def tally(arm,n,field):
            return sum(r['access'][n][field] for d in rows for r in d['stats'][arm]['receivers'])
        final = {a:tally(a,4,'end') for a in ARMS}
        def improvement(a,b):
            def loss(method):
                return (sum(d['stats'][method]['post']['errors'] for d in rows),
                        sum(d['stats'][method]['new']['1024']['errors'] for d in rows))
            return all(u<v for u,v in zip(loss(a),loss(b),strict=True))
        def access_gain(a,b):
            return any(tally(a,i,'available')>tally(b,i,'available') for i in (2,4))
        qualified = {}
        for a in ARMS[1:]:
            common = [d['comparisons'][a+'-Support']['strict'] for d in rows]
            strict = sum(v['other']-v['current'] for v in common)>0
            qualified[a] = (not false and strict and improvement(a,'Support') and
                            final[a]>=4*len(seeds) and final[a]>=final['Support'])
        sender = (improvement('Senders','Support') and improvement('Both','Votes')
                  and access_gain('Senders','Support') and access_gain('Both','Votes'))
        votes = improvement('Votes','Support') and improvement('Both','Senders')
        double = improvement('Both','Senders') and improvement('Both','Votes')
        blocks[k] = dict(false_alarms=false,solved=final,practice=final['Support']>=len(seeds)*4,
                         qualified=qualified,senders=sender,votes=votes,double=double)
    def passes(key):
        return blocks['earlier'][key] and blocks['fresh'][key]
    pool = ['Both'] if passes('double') else ['Senders','Votes']
    preferred = [a for a in pool if all(d['qualified'][a] for d in blocks.values())]
    return dict(blocks=blocks,practice=passes('practice'),senders=passes('senders'),
                votes=passes('votes'),preferred=preferred)


def anchors(folder,cases,evidence):
    for stem,digest in PINS.items():
        raw = (folder/(stem+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==digest
        prev = json.loads(raw)
        for name,item in evidence.items():
            rec = item['records']['Support']
            if stem=='evidence':
                original = prev[name]
                assert item['layout']==original['layout'] and item['test']==original['test']
                assert item['training'][:640]==original['training']
                control = original['records']['Support']
                assert rec['stages']['640']['before']==control['end']
                for j in range(8):
                    assert rec['trace'][j][:640]==control['trace'][j]
                for t,stage in control['stages'].items():
                    assert dict(stage,sender_bins=192)==rec['stages'][t]
                    if t!='128':
                        assert rec['decisions'][t]==original['decisions']['Support'][t]
            else:
                a,b = cases[name]['stats']['Support'],prev['cases'][name]
                assert a['blocks'][:5]==b['stats']['Support']['blocks']
                assert a['first']==b['stats']['Support']['late']
                for dest,src in [('new','new'),('old','stats')]:
                    if b[src]:
                        for stamp,scores in b[src]['Support']['frozen'].items():
                            assert scores==a[dest][stamp.replace('640','640-before')]


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    files = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        digest,name = line.split()
        raw = (args.out/name).read_bytes()
        assert name not in files and sha256(raw).hexdigest()==digest
        files[name] = json.loads(raw) if name.endswith('.json') else None
    assert set(files)=={'summary.json','cpu.json','evidence.json','comparison.html'}
    report,evidence = files['summary.json'],files['evidence.json']
    cases = report['cases']
    assert set(cases)==set(evidence)==set(files['cpu.json'])=={f'{s}-{t}' for s,t in product(PRIOR+FRESH,TASKS)}
    assert all(set(v)==set(ARMS) and all(0<x<float('inf') for x in v.values()) for v in files['cpu.json'].values())
    anchors(args.base,cases,evidence)
    counts = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in pool.map(trial,[(k,v,cases[k]) for k,v in evidence.items()]):
            counts.update(result)
    assert decision(cases,evidence)==report['decision']
    print('Verified C69, all alarms, votes, costs, ranking, decisions, predictions and gates',dict(counts))
    print(report['decision'])


if __name__=='__main__':
    main()

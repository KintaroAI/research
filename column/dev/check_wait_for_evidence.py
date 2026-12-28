"""C103 self-review. Restore every sender from transition constraints and vote histories."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import check_unique_rule as c101
from check_unique_rule import c93, prior, audit, R, STAGES

BLOCKS = dict(reused=sum(c101.COHORTS.values(), []),
              first=list(range(103001,103097)),second=list(range(103097,103193)))
FRESH = ('first', 'second')
MOVES = ['Move'+str(i) for i in range(1,8)]
METHODS = ['Wait','Together']+c101.FIXED+c101.REASSIGNED+MOVES
LOOKUP = lru_cache(maxsize=1)(audit.catalog)


def restored_sender(raw, y, teacher, pair, cut, assigned):
    """A witness eliminates a candidate at its first mismatching transition."""
    transitions = []
    changed = ''.join(str(int(y[k-1][teacher] != y[k][teacher])) for k in range(cut,1024))
    bits = [prior.key(x,pair) for x in raw[cut-1:1024]]
    for i, value in enumerate(changed, 1):
        p, q = bits[i-1], bits[i]
        if p != q:
            transitions.append((i,p,q,int(value)))
    candidates = tuple(f'{v:04b}' for v in (1,2,4,6,7))
    conflicts = [[t for t,a,b,v in transitions if (f[a] != f[b]) != v] for f in candidates]
    # The second-largest elimination time gives the first unique fit
    # only if the last remaining candidate survives that scene.
    last = len(changed)
    endpoints = sorted(next(iter(row),last+1) for row in conflicts)
    ready = endpoints[-2] < endpoints[-1]
    unresolved = assigned is None and not ready
    duration = assigned if assigned is not None else (endpoints[-2] if ready else last)
    assert 0 < duration <= last
    errors = [sum(t <= duration for t in row) for row in conflicts]
    table = candidates[errors.index(min(errors))]
    if table[bits[0]] == '1':
        table = table.translate(audit.FLIP)
    if unresolved:
        table = '0000'
    rule = dict(start=bits[0], events=sum(t <= duration for t,*_ in transitions),
               table=table, misses=errors, ties=errors.count(min(errors)))
    sent = ''.join(table[x] for x in bits[duration+1:])
    return rule, changed[:duration], sent, unresolved


def replay(seed,raw,y,method,timing,hits,waits):
    cut = timing['cut']
    count = [Counter(j for t,j in row if t<=cut) for row in hits]
    support = [sorted(i for _,i in sorted((-c[j],j) for j in range(24))[:4]) for c in count]
    net = prior.pair_up(seed,'Demand',support)
    stops,teaching,signals,unresolved = [],[],[],[]
    net['rules'] = []
    for j,pair in enumerate(net['senders']):
        forced = waits[method][j] if method in MOVES else None
        rule,lesson,answer,failed = restored_sender(raw,y,net['teachers'][j],pair,cut,forced)
        if failed:
            unresolved.append(j)
        net['rules'].append(rule)
        teaching.append(lesson)
        signals.append(answer)
        stops.append(cut+len(lesson))
    history = dict(counts=[[c[i] for i in range(24)] for c in count], lessons=teaching, signals=signals)
    guesses = [['0']*8 for _ in range(1024)]
    starts = [max(stops) if method == 'Together' else max(stops[j] for j in route) for route in net['routes']]
    snapshots = {step:dict(scene=step,tables=[],seen=[]) for step in STAGES}
    first = []
    net['margins'] = []
    for r, pair in enumerate(net['routes']):
        visits = [None]*4
        one,zero = [0]*4,[0]*4
        pos = starts[r]
        for step in STAGES:
            while pos < step:
                code = int(''.join(signals[j][pos-stops[j]] for j in pair),2)
                guesses[pos][r] = str(int(one[code]>zero[code]))
                votes = one if y[pos][r]=='1' else zero
                votes[code] += 1
                if visits[code] is None:
                    visits[code] = pos+1
                pos += 1
            snapshots[step]['tables'].append(''.join(str(int(a>b)) for a,b in zip(one,zero,strict=True)))
            snapshots[step]['seen'].append(sum(2**k for k,t in enumerate(visits) if t is not None))
        first.append(visits)
        net['margins'].append([a-b for a,b in zip(one,zero,strict=True)])
    net.update(seen=snapshots[1024]['seen'],tables=snapshots[1024]['tables'])
    reported = [''.join(str(int(v==answer)) for v,answer in zip(row,truth,strict=True))
                for row,truth in zip(guesses,y[:1024],strict=True)]
    history.update(guesses=list(map(''.join,guesses)),reports=reported,snapshots=list(snapshots.values()))
    sched = dict(discovery=timing, starts=[i+1 for i in starts], stops=stops, first=first, forced=[],
                 unresolved=unresolved)
    return net, history, sched


def inspect_arm(seed,raw,y,method,clock,hits,waits,actual,score,ref):
    net,rec,sched = replay(seed,raw,y,method,clock,hits,waits)
    assert net == score['net'] and sched == score['schedule']
    rec['probes'], probes, effects = c101.probes(net,raw,y)
    assert rec == actual
    live = [sum(s.count('0') for s in rec['reports'][j:j+128]) for j in range(0,1024,128)]
    paths,domains = audit.domains(net,ref)
    cases = [Counter((prior.key(x,route),y[t+1024][r]) for t,x in enumerate(probes))
             for r,route in enumerate(net['routes'])]
    panels = []
    for view in rec['snapshots']:
        total = exact = full = correct = 0
        for r,table in enumerate(view['tables']):
            complete = view['seen'][r] == 15
            fit = all(table[key] == truth for key,truth in domains[r])
            correct += fit
            full += complete
            exact += complete and fit and paths[r]['support']
            total += sum(n for (index,response),n in cases[r].items() if table[index] != response)
        t = view['scene']
        panels.append(dict(scene=t, full=full, exact=exact, functional=correct, errors=total, live=sum(live[:t//128])))
    alias = {'Wait':'Unique','Together':'Barrier'}.get(method,'Shift1')
    cost = c101.work(net,sched,alias)
    if method in MOVES:
        cost['schedule_bits'] = 10*len(net['rules'])
    if sched['unresolved']:
        missing = set(sched['unresolved'])
        if method == 'Together':
            cost['release_bits'] = len(net['rules'])-len(missing)
        else:
            cost['release_bits'] = 16-sum(h in missing for pair in net['routes'] for h in pair)
    assert score == dict(net=net, schedule=sched, costs=cost, paths=paths, live=live,
        lower=c93.lower(net,ref), checkpoints=panels, **effects)


def verify_extensions(layout,traces):
    a,b = [layout['stats'][m] for m in ('Unique','Wait')]
    result, affects = [], set()
    for i in a['schedule']['forced']:
        subs = [j for j,route in enumerate(a['net']['routes']) if i in route]
        affects.update(subs)
        result.append(dict(sender=i,subscribers=subs,
            extra=b['schedule']['stops'][i]-a['schedule']['stops'][i],
            unresolved=i in b['schedule']['unresolved'],
            changed=a['net']['rules'][i]['table']!=b['net']['rules'][i]['table']))
    assert result == layout['extensions']
    for r in R:
        end = a['schedule']['discovery']['cut']+256 if r in affects else 1024
        assert all(traces['Unique']['guesses'][t][r]==traces['Wait']['guesses'][t][r] for t in range(end))
        if r not in affects:
            assert a['net']['margins'][r] == b['net']['margins'][r]
            assert a['paths'][r] == b['paths'][r]
    assert layout['stats']['Together']['net']['rules'] == b['net']['rules']
    assert traces['Wait']['signals'] == traces['Together']['signals']


def verify_layout(job):
    seed,layout,raw_history,prior_data = job
    raw,records = raw_history['stream'],raw_history['records']
    spec,y = c93.generate(seed,prior_data,raw,LOOKUP())
    assert all(layout[x]==v for x,v in spec.items())
    hits,clock = c93.events(raw,y)
    stats = layout['stats']
    for candidate in ('Unique','Wait'):
        v=stats[candidate]
        rotations = c101.assignments(v['net'],[t-clock['cut'] for t in v['schedule']['stops']])
        if candidate == 'Unique':
            capped = rotations
        else:
            extended = {k.replace('Shift','Move'):a for k,a in rotations.items()}
    assert set(stats) == set(records) == set(c101.FIXED+['Wait','Together']) | set(capped) | set(extended)
    for arm,fit in stats.items():
        if arm in ('Wait','Together',*MOVES):
            inspect_arm(seed,raw,y,arm,clock,hits,extended,records[arm],fit,spec['ref'])
        else:
            c101.validate_arm(seed,raw,y,arm,clock,hits,capped,records[arm],fit,spec['ref'])
        if arm in capped or arm in extended:
            src=stats['Wait' if arm in extended else 'Unique']
            for metric in ('stops','starts'):
                assert sorted(src['schedule'][metric]) == sorted(fit['schedule'][metric])
            for key in ('delivered','reader_reads','sender_reads','teacher_bits'):
                assert src['costs'][key] == fit['costs'][key]
    verify_extensions(layout,records)
    return len(stats)


def validate_summary(summary):
    expected,paired = {},{}
    for group,keys in BLOCKS.items():
        batch = [summary['layouts'][str(k)]['stats'] for k in keys]
        expected[group] = {name:c101.rollup([row[name] for row in batch]) for name in METHODS
                           if all(name in row for row in batch)}
        rows={}
        for rival in ['Direct','Local','Unique','Together','Fixed64','Fixed128','Fixed256']:
            series={}
            for i,step in enumerate(STAGES):
                summaries=expected[group]
                n = summaries['Wait']['exact_'+str(step)]-summaries[rival]['exact_'+str(step)]
                err = summaries[rival]['errors_'+str(step)]-summaries['Wait']['errors_'+str(step)]
                sol,prob=[],[]
                for example in batch:
                    lead,other = [example[m]['checkpoints'][i] for m in ('Wait',rival)]
                    sol.append(lead['exact']-other['exact'])
                    prob.append(other['errors']-lead['errors'])
                assert sum(sol)==n and sum(prob)==err
                series[str(step)] = dict(difference=[n,err],more=sum(v>0 for v in sol),fewer=sum(v<0 for v in sol),
                     lower=sum(v>0 for v in prob),higher=sum(v<0 for v in prob),wins=n>0 and err>0,
                     leave_one_out=n>max(sol) and err>max(prob))
            rows[rival]=series
        paired[group]=rows
    assert expected==summary['scores'] and paired==summary['paired']
    def all_win(rival,step):
        return all(paired[g][rival][str(step)]['wins'] for g in FRESH)
    benchmarks={r:[t for t in STAGES if all_win(r,t)] for r in ('Local','Direct')}
    control={r:all_win(r,1024) for r in ('Together','Fixed64','Fixed128','Fixed256')}
    control['Move']=True
    repaired=True
    for metric,direction in [('errors_1024',-1),('exact_1024',1)]:
        gains=[]
        for g in FRESH:
            scores=expected[g]
            gains.append(direction*(scores['Wait'][metric]-scores['Unique'][metric]))
            if not set(MOVES)<=set(scores) or sum(direction*(scores['Wait'][metric]-scores[m][metric])
                                                   for m in MOVES)<=0:
                control['Move']=False
        repaired &= min(gains)>=0 and max(gains)>0
    robust=all(paired[g]['Local']['640']['leave_one_out'] for g in FRESH)
    assert summary['decision']==dict(**benchmarks,controls=control,repair=repaired,robust640=robust)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--base',type=Path,required=True)
    args.add_argument('--out',type=Path,required=True)
    args.add_argument('--jobs',type=int,default=5)
    opt=args.parse_args()
    base=c93.load(opt.base,'summary.json','b6e19ce539253bf93e8b79d8c8e479b3b11c4c995fc38d4e7f8b6062f6c4b8cf')
    history=c93.load(opt.base,'evidence.json','a4df0319703423fe70e69952c90b823a6539e3b7bc5cd48129b4b09623e0acd3')
    names=set()
    for line in (opt.out/'SHA256SUMS').read_text().splitlines():
        digest,file=line.split()
        assert file not in names and sha256((opt.out/file).read_bytes()).hexdigest()==digest
        names.add(file)
    assert names=={'summary.json','evidence.json','resources.json','comparison.html'}
    template=Path(__file__).with_name('wait_for_evidence.html.in').read_text()
    assert template.count('@SUMMARY@')==1
    assert template.replace('@SUMMARY@',(opt.out/'summary.json').read_text().rstrip())+'\n'==(opt.out/'comparison.html').read_text()
    summary,evidence,cpu=[json.loads((opt.out/(name+'.json')).read_bytes()) for name in ('summary','evidence','resources')]
    assert summary['groups']==BLOCKS and summary['arms']==METHODS
    assert set(cpu)==set(summary['layouts'])==set(evidence)==set(map(str,sum(BLOCKS.values(),[])))
    jobs=[]
    practiced,probed,other,shared=set(),set(),set(),set()
    for seed,layout in summary['layouts'].items():
        rec=evidence[seed]
        assert set(cpu[seed])==set(layout['stats'])
        for duration in cpu[seed].values():
            assert set(duration)=={'training','serving','diagnostics'} and all(0<t<3600 for t in duration.values())
        raw=rec['stream']
        older,held=set(raw[:1024]),set(raw[1024:])
        assert not older&held and len(held)==1024
        other.update(older&probed,held&practiced)
        shared.update(held&probed)
        practiced.update(older)
        probed.update(held)
        snapshot={}
        if int(seed) in BLOCKS['reused']:
            original=base['layouts'][seed]
            for name in c101.FIXED+c101.REASSIGNED:
                assert layout['stats'][name]==original['stats'][name]
                assert rec['records'][name]==history[seed]['records'][name]
            assert raw==history[seed]['stream']
            snapshot=dict(summary=dict(layouts={seed:original}),evidence={seed:{'stream':raw}})
        jobs.append((seed,layout,rec,snapshot))
    assert summary['overlap']==dict(other_practice=len(other),other_probes=len(shared))
    total=0
    with ProcessPoolExecutor(opt.jobs) as pool:
        for i,n in enumerate(pool.map(verify_layout,jobs),1):
            total+=n
            if i%12==0:
                print('Verified',i,'layouts and',total,'fits',flush=True)
    validate_summary(summary)
    print('All C101 controls, new fits, costs, decisions, overlaps and viewer verified')


if __name__ == '__main__':
    main()

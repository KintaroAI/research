"""C107 self-review. Reconstruct the records from per-context lists of visit times."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path

import check_visible_changes as prior
from check_visible_changes import R,STEPS,PREFIX,RAW,FUNCTIONS

BLOCKS = dict(reused=list(range(10101,10125))+list(range(10501,10525)),
              first=list(range(10701,10725)),second=list(range(10725,10749)))
METHODS = ['Last','Adjacent','First','Changes','Known','LastKnown','Pattern','Direct','Late']
EARLIER = dict(Adjacent='Visible',Known='Known',Direct='Direct',Late='Late')
PINS = dict(summary='354259df38a1427720542ef3efd4df05206a3bcf5378ae8c7a4d57929781069b',
            evidence='a9f862e92beae3c108f9b4e8e9cef667b91930bb7bb26db5ebc79f28ffbfc732')
FLIP = str.maketrans('01','10')


def mask(bank):
    return sum(2**i for i,f in enumerate(FUNCTIONS) if f in bank)


def packets(wires,facts):
    inputs,_,output = facts
    return [''.join(str(2*inputs[t][p]+int(output[t][j])) for j,p in
                    zip(wires['teachers'],wires['partners'],strict=True)) for t in range(512)]


def restore(facts,wires,method,j):
    """Find the first contradiction of each candidate in an admitted comparison."""
    inputs,low,y = facts
    predictor = wires['teachers'][j]
    partner = wires['partners'][j]
    visits = [[t for t in range(512) if inputs[t][partner]==b] for b in range(4)]
    own = [row[j] for row in inputs[:512]]
    label = [int(row[predictor]) for row in y[:512]]
    candidates = [v for v in FUNCTIONS if v!='0110' or method not in ('Known','LastKnown')]
    previous = method in ('Adjacent','Known')
    tags = ['-']*512
    positives = [513]*4
    cutoffs = {f:513 for f in candidates}
    contrasts = {}
    if method!='Pattern':
        for b,times in enumerate(visits):
            for ix,t in enumerate(times[1:],1):
                k = times[0] if method=='First' else times[ix-1]
                if own[k]==own[t]:
                    assert label[k]==label[t]
                    continue
                contrasts[t] = (k,b)
                if previous and k+1<t:
                    tags[t] = 'g'
                elif label[k]!=label[t]:
                    positives[b] = min(positives[b],t)
                    tags[t] = '+'
                elif method in ('Known','LastKnown','Changes') or t<positives[b]:
                    tags[t] = '.'
                else:
                    tags[t] = '='
                if tags[t] in ('+','='):
                    diff = label[k]!=label[t]
                    assert diff==(low[t][j]!=low[k][j])
                    for f in candidates:
                        if (f[own[k]]!=f[own[t]])!=diff:
                            cutoffs[f] = min(t,cutoffs[f])
    trace = {}
    if method in ('Adjacent','Last'):
        for t,(k,b) in contrasts.items():
            state = mask({f for f,v in cutoffs.items() if v>t})
            trace[t] = ([k+1,t+1,b,own[k],own[t],label[k],label[t]],tags[t],state)
    snapshots = {}
    for step in STEPS:
        word = count = pos = neg = 0
        bank = {f for f,when in cutoffs.items() if when>=step}
        active = sum(2**b for b,t in enumerate(positives) if t<step)
        for b,times in enumerate(visits):
            past = [t for t in times if t<step]
            if not past:
                continue
            if method=='Pattern':
                mapping = {own[t]:label[t] for t in past}
                count += len(mapping)
                word += sum((2+out)*4**(4*b+key) for key,out in mapping.items())
                if len(set(mapping.values()))==2:
                    active += 2**b
                    total = sum(mapping.values())
                    unequal = total*(len(mapping)-total)
                    pos += unequal
                    neg += len(mapping)*(len(mapping)-1)//2-unequal
                    # A candidate must induce the same partition as the answers.
                    bank = {f for f in bank if len({int(f[key])^out for key,out in mapping.items()})==1}
            else:
                t = past[0] if method=='First' else past[-1]
                word += (8+2*own[t]+label[t])*16**b
                count += 1
        assert bank
        table = min(bank)
        if table[own[0]]=='1':
            table = table.translate(FLIP)
        snapshots[str(step)] = dict(word=word,first=own[0],stored=count,alive=mask(bank),mask=active,
                                    scan_changes=pos,scan_silences=neg,table=table)
    return tags,snapshots,trace


def diagnosis(q,hidden):
    actual = hidden if hidden[0]=='0' else hidden.translate(FLIP)
    assert q['alive'] & mask([actual])
    viable = bin(q['alive']).count('1')
    return dict(unique=int(viable==1),remaining=viable,stored=q['stored'],
                right=int(q['table'] in (hidden,hidden.translate(FLIP))))


def budget(method,log):
    votes = 8192 if method=='Direct' else 4096
    if method in RAW:
        return dict(reports=8192,raw=votes*4,packets=0,bits=0,reads=0,writes=0,
                    comparisons=0,changes=0,silence=0,held=0,gaps=0,votes=votes,
                    calls=0,delivered=0,slots=0,memory=0,working=0,entries=128,lookups=8)
    tags=Counter(c for row in log['actions'] for c in row)
    final=log['lower']['512']
    stored = sum(v['stored'] for v in final)
    if method=='Pattern':
        hits = sum(v['scan_changes'] for v in final)
        silent = sum(v['scan_silences'] for v in final)
        checks = (hits+silent)*5
    else:
        hits,silent = tags['+'],tags['=']
        checks = (4096-tags['-'])*(4 if method in ('Known','LastKnown') else 5)
    state = dict(Last=27,Adjacent=29,First=27,Changes=27,Known=28,LastKnown=26,Pattern=34)
    return dict(reports=8192,raw=4*4096+2*4096,packets=4096,bits=4096*3,
                reads=128 if method=='Pattern' else 4096,writes=stored if method=='First' else 4096,
                comparisons=checks,changes=hits,silence=silent,held=tags['.'],gaps=tags['g'],votes=votes,
                calls=4096,delivered=8192,slots=stored,memory=256 if method=='Pattern' else 128,
                working=8*state[method],entries=64,lookups=16)


def readout(raw,wires,secret,ref,facts,method,senders):
    inputs,_,y = facts
    layered = method not in RAW
    source = [''.join(senders[j]['table'][a] for j,a in enumerate(row)) for row in inputs] if layered else raw
    patterns = [[prior.index(x,v) for v in wires['routes' if layered else 'quartets']] for x in source]
    start = 0 if method=='Direct' else 512
    indices = range(4 if layered else 16)
    panels,log = {},dict(signals=source[512:1024] if layered else [],upper={},guesses=[],reports=[])
    ones,zero = [Counter() for _ in R],[Counter() for _ in R]
    for t,row in enumerate(patterns[:1024]):
        guess = ''.join(str(int(ones[j][a]>zero[j][a])) for j,a in enumerate(row))
        reply = ''.join(str(int(g==v)) for g,v in zip(guess,y[t],strict=True))
        log['guesses'].append(guess)
        log['reports'].append(reply)
        if t<start:
            continue
        for j,a in enumerate(row):
            (ones if y[t][j]=='1' else zero)[j][a]+=1
        if t+1 not in PREFIX:
            continue
        tables = [''.join(str(int(ones[j][k]>zero[j][k])) for k in indices) for j in R]
        visits = [[ones[j][k]+zero[j][k] for k in indices] for j in R]
        log['upper'][str(t+1)] = dict(tables=tables,visits=visits)
        readers = []
        frozen = [''.join(tables[j][a] for j,a in enumerate(q)) for q in patterns[1024:1536]]
        for j,table in enumerate(tables):
            if layered:
                u,v = (senders[i]['table'] for i in wires['routes'][j])
                actual = ''.join(table[int(a+b,2)] for a,b in product(u,v))
            else:
                actual = table
            full = all(visits[j])
            ok = actual==ref['domains'][j]['truth']
            errors = sum(x[j]!=v[j] for x,v in zip(frozen,y[1024:1536],strict=True))
            readers.append(dict(solved=int(full and ok),full=int(full),functional=int(ok),errors=errors,
                                votes=[ones[j][k]-zero[j][k] for k in indices],visits=visits[j],table=table))
        panel = {k:sum(v[k] for v in readers) for k in ('solved','full','functional','errors')}
        panels[str(t+1)] = dict(**panel,live=sum(8-row.count('1') for row in log['reports']))
    effects,log['probes'] = prior.manipulate(source,tables,wires,secret,facts,frozen,layered)
    return panels,readers,effects,log


def restore_arm(raw,wires,secret,ref,facts,method):
    actions,history,trace,senders,checks = [],{},{},[],{}
    if method not in RAW:
        history = {str(k):[] for k in STEPS}
        for j in R:
            tags,states,trace[j] = restore(facts,wires,method,j)
            actions.append(tags)
            for t,q in states.items():
                history[t].append(q)
        for t,rows in history.items():
            diag = [diagnosis(v,secret['lower'][j]) for j,v in enumerate(rows)]
            checks[t] = prior.total(diag)
        senders = [v|d for v,d in zip(history['512'],diag,strict=True)]
    panels,readers,effects,log = readout(raw,wires,secret,ref,facts,method,senders)
    log.update(packets=packets(wires,facts) if actions else [],lower=history,
               actions=[''.join(x) for x in zip(*actions,strict=True)])
    stats = dict(senders=senders,readers=readers,lower=checks,upper=panels,effects=effects,
                 costs=budget(method,log))
    return stats,log,trace


def audit_layout(job):
    seed,row,history,legacy = job
    raw = history['stream']
    wires,secret,_,_ = prior.world(seed,raw)
    assert wires==row['wires'] and secret==row['secret']
    facts = prior.answers(wires,secret,raw)
    ref = prior.oracle(wires,secret,raw,facts)
    assert row['ref']==ref
    if legacy:
        base,evidence = legacy
        assert history['stream']==evidence['stream']
        assert all(row[k]==base[k] for k in ('wires','secret','ref'))
    assert set(row['stats'])==set(history['records'])==set(METHODS)
    traces = {}
    for m in METHODS:
        stats,log,traces[m] = restore_arm(raw,wires,secret,ref,facts,m)
        actual = row['stats'][m]
        assert stats==actual,(seed,m,[k for k in stats if stats[k]!=actual.get(k)])
        assert log==history['records'][m],(seed,m,[k for k in log if log[k]!=history['records'][m].get(k)])
        if legacy and m in EARLIER:
            previous = EARLIER[m]
            orig = evidence['records'][previous]
            assert all(log[k]==orig[k] for k in ('reports','guesses','signals','upper','probes'))
            assert all(stats[k]==base['stats'][previous][k] for k in ('effects','readers','upper'))
            for t,snapshot in log['lower'].items():
                for i,q in enumerate(snapshot):
                    old = orig['lower'][t][i]
                    rules = [f for f in FUNCTIONS if previous!='Known' or f!='0110']
                    allowed = [v for v,n in zip(rules,old['misses'],strict=True) if n==0]
                    assert mask(allowed)==q['alive'] and old['table']==q['table'] and old['mask']==q['mask']
    for j in R:
        trace = []
        for t in sorted(traces['Last'][j]):
            x,l,u = traces['Last'][j][t]
            z,a,v = traces['Adjacent'][j][t]
            assert x==z
            trace.append([*x,l,a,u,v])
        assert row['traces'][j]==trace
        for t in map(str,STEPS):
            l,a,p = (history['records'][n]['lower'][t][j] for n in ('Last','Adjacent','Pattern'))
            assert (p['alive']&l['alive'])==p['alive']
            assert (l['alive']&a['alive'])==l['alive']
            assert l['word']==a['word']
    for k in ('raw','bits','comparisons','reads','writes','votes'):
        assert row['stats']['Last']['costs'][k]==row['stats']['Adjacent']['costs'][k]
    return seed


def validate(summary,history):
    assert summary['groups']==BLOCKS and summary['arms']==METHODS
    assert set(history)==set(summary['layouts'])==set(map(str,sum(BLOCKS.values(),[])))
    accepted = {m:True for m in METHODS[1:]}
    for g,keys in BLOCKS.items():
        rows = [summary['layouts'][str(seed)]['stats'] for seed in keys]
        scores = {m:prior.reduce_sums([{k:l[m][k] for k in ('lower','upper','costs','effects')} for l in rows])
                  for m in METHODS}
        assert summary['scores'][g]==scores
        for rival in METHODS[1:]:
            criteria = [('upper','1024','solved',1),('upper','1024','errors',-1)]
            if rival not in RAW:
                criteria[:0] = [('lower','512','unique',1),('lower','512','right',1)]
            values = []
            for part,t,k,factor in criteria:
                def gap(x):
                    return factor*(x['Last'][part][t][k]-x[rival][part][t][k])
                delta = gap(scores)
                pairs = list(map(gap,rows))
                assert sum(pairs)==delta
                values.append(dict(delta=delta,more=sum(d>0 for d in pairs),less=sum(d<0 for d in pairs),
                                   omit=all(delta-d>0 for d in pairs)))
            win = min(v['delta'] for v in values)>0
            stable = all(v['omit'] for v in values)
            assert summary['paired'][g][rival]==dict(metrics=values,win=win,stable=stable)
            if g!='reused':
                accepted[rival] &= win
    assert summary['decision']==accepted
    probes,seen,duplicates = set(),set(),set()
    for q in history.values():
        seen.update(q['stream'][:1024])
        new = set(q['stream'][1024:])
        duplicates |= probes & new
        probes |= new
    assert summary['overlap']==dict(other_practice=len(seen&probes),other_probes=len(duplicates))


def verify(base,out,jobs):
    pinned = {}
    for key,wanted in PINS.items():
        raw = (base/(key+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==wanted
        pinned[key] = json.loads(raw)
    names = ['summary.json','evidence.json','resources.json','comparison.html']
    buffers = [(out/name).read_bytes() for name in names]
    assert (out/'SHA256SUMS').read_text()==''.join(sha256(raw).hexdigest()+'  '+name+'\n'
                                                   for raw,name in zip(buffers,names,strict=True))
    summary,history,cpu = map(json.loads,buffers[:3])
    template = Path(__file__).with_name('context_bits.html.in').read_text()
    assert template.count('@SUMMARY@')==1
    assert buffers[-1].decode()==template.replace('@SUMMARY@',buffers[0].decode().rstrip('\n'))+'\n'
    assert set(cpu)==set(history)
    validate(summary,history)
    work = []
    for key,record in history.items():
        old = None
        if int(key) in BLOCKS['reused']:
            old = pinned['summary']['layouts'][key],pinned['evidence'][key]
        assert set(cpu[key])==set(METHODS)
        for item in cpu[key].values():
            assert set(item)=={'training','serving','diagnostics'} and min(item.values())>0
        work.append((key,summary['layouts'][key],record,old))
    with ProcessPoolExecutor(jobs) as pool:
        for i,_ in enumerate(pool.map(audit_layout,work),1):
            if i%8==0:
                print('Verified',i,'layouts and',i*len(METHODS),'fits')
    print('All C105 controls, observations, comparisons, memory states, forecasts, work, decisions and viewer verified')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--jobs',type=int,default=4)
    args = cli.parse_args()
    verify(args.base,args.out,args.jobs)

"""C107. Teach from one remembered observation per partner input, with equal-access controls."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import process_time

import visible_changes as prior
from visible_changes import RULES, READERS, DIRECT, TEACH, PRACTICE, bits, pattern, send, read, encode

GROUPS = dict(reused=prior.GROUPS['reused']+prior.GROUPS['fresh'],
              first=tuple(range(10701,10725)),second=tuple(range(10725,10749)))
ARMS = ('Last','Adjacent','First','Changes','Known','LastKnown','Pattern',*DIRECT)
ADJACENT = ('Adjacent','Known')
KNOWN = ('Known','LastKnown')
PREVIOUS = dict(Adjacent='Visible',Known='Known',Direct='Direct',Late='Late')
PINS = dict(summary='354259df38a1427720542ef3efd4df05206a3bcf5378ae8c7a4d57929781069b',
            evidence='a9f862e92beae3c108f9b4e8e9cef667b91930bb7bb26db5ebc79f28ffbfc732')


def pinned(root):
    old = {}
    for name,wanted in PINS.items():
        content = (root/(name+'.json')).read_bytes()
        assert sha256(content).hexdigest()==wanted
        old[name] = json.loads(content)
    return old


def put(word,key,y):
    """A packed table of sixteen validity bits and sixteen answer bits."""
    return (word & ~(3 << (2*key))) | ((2|y) << (2*key))


def get(word,key):
    return (word >> (2*key)) & 1


def matching(old,new,changed,known=False):
    permitted = 0
    for j,f in enumerate(RULES):
        if known and f=='0110':
            continue
        if (f[old]!=f[new])==changed:
            permitted |= 1<<j
    return permitted


def decode(word,first,alive,mask,stored,positive=0,silent=0):
    assert alive
    winner = RULES[(alive & -alive).bit_length()-1]
    return dict(word=word,alive=alive,mask=mask,stored=stored,first=first,
                table=bits(int(v!=winner[first]) for v in winner),
                scan_changes=positive,scan_silences=silent)


def scan(word,first):
    """Pattern evaluates each distinct unordered comparison within a witnessed context."""
    alive,mask,stored,positive,silent = 31,0,0,0,0
    for b in range(4):
        entries = []
        for a in range(4):
            slot = (word>>(2*(4*b+a))) & 3
            if slot & 2:
                stored += 1
                entries.append((a,slot&1))
        if len({y for _,y in entries})==2:
            mask |= 1<<b
            for (a,y),(c,z) in combinations(entries,2):
                alive &= matching(a,c,y!=z)
                positive += y!=z
                silent += y==z
    return decode(word,first,alive,mask,stored,positive,silent)


class Record:
    """One previous raw input and recovered answer at each of four partner patterns."""
    def __init__(self,name,first):
        self.name,self.first,self.word = name,first,0
        if name!='Pattern':
            self.mask = 0
            self.alive = 23 if name in KNOWN else 31  # 23 excludes XOR, bit 3
        if name in ADJACENT:
            self.previous = None

    def observe(self,a,b,y):
        if self.name=='Pattern':
            self.word = put(self.word,4*b+a,y)
            return '-'
        shift = 4*b
        prev = (self.word>>shift) & 15
        if self.name!='First' or not prev:
            self.word = (self.word & ~(15<<shift)) | ((8|(a<<1)|y)<<shift)
        adjacent = True
        if self.name in ADJACENT:
            adjacent,self.previous = self.previous==b,b
        old = (prev>>1)&3
        if not prev or old==a:
            return '-'
        changed = (prev&1)!=y
        # Adjacent computes the same checks and drops their effect on a return.
        mask = matching(old,a,changed,self.name in KNOWN)
        if not adjacent:
            return 'g'
        if changed:
            self.mask |= 1<<b
        elif self.name in ('Known','LastKnown','Changes') or not self.mask & (1<<b):
            return '.'
        self.alive &= mask
        assert self.alive
        return '+' if changed else '='

    def snapshot(self):
        if self.name=='Pattern':
            return scan(self.word,self.first)
        stored = sum((self.word>>(4*b+3))&1 for b in range(4))
        return decode(self.word,self.first,self.alive,self.mask,stored)


def train(stream,wires,name):
    assert name in ARMS
    direct = name in DIRECT
    net = dict(senders=[] if direct else wires['pairs'],rules=[],
               routes=wires['quartets' if direct else 'routes'])
    log = dict(guesses=[],reports=[],signals=[],packets=[],actions=[],lower={},upper={})
    # Visits and raw baseline vote totals are scorer logs. The packed lookup drives Direct and Late.
    visits = [[0]*(16 if direct else 4) for _ in READERS]
    votes = [[0]*len(v) for v in visits]
    if direct:
        words = [0]*8
    for t,(x,feedback) in enumerate(stream,1):
        active = t>512 or name=='Direct'
        if active:
            source = x if direct else send(x,net)
            if not direct:
                log['signals'].append(bits(source))
            keys = [pattern(source,route) for route in net['routes']]
            guess = [get(words[i],k) if direct else int(votes[i][k]>0) for i,k in enumerate(keys)]
        else:
            guess = [0]*8
        reply = feedback(guess)
        answer = [int(v==r) for v,r in zip(guess,reply,strict=True)]
        log['guesses'].append(bits(guess))
        log['reports'].append(bits(reply))
        if active:
            for r,k in enumerate(keys):
                if direct:
                    words[r] = put(words[r],k,answer[r])
                visits[r][k] += 1
                votes[r][k] += 1 if answer[r] else -1
        elif not direct:
            own = [pattern(x,p) for p in wires['pairs']]
            if t==1:
                units = [Record(name,k) for k in own]
            packets = [2*pattern(x,wires['pairs'][p])+answer[r]
                       for p,r in zip(wires['partners'],wires['teachers'],strict=True)]
            log['packets'].append(bits(packets))
            log['actions'].append(''.join(unit.observe(a,v>>1,v&1)
                                          for unit,a,v in zip(units,own,packets,strict=True)))
            if t in TEACH:
                snap = [unit.snapshot() for unit in units]
                log['lower'][str(t)] = snap
                if t==512:
                    net['rules'] = [dict(table=q['table']) for q in snap]
                    del units
        if t in PRACTICE:
            if direct:
                net['tables'] = [bits(get(word,k) for k in range(16)) for word in words]
            else:
                net['tables'] = [bits(int(v>0) for v in row) for row in votes]
            log['upper'][str(t)] = dict(tables=net['tables'],visits=[v.copy() for v in visits])
    assert t==1024
    return net,votes,log


def cost(name,log):
    direct = name in DIRECT
    raw_votes = 8192 if name=='Direct' else 4096
    if direct:
        return dict(raw=4*raw_votes,reports=8192,packets=0,bits=0,reads=0,writes=0,
                    comparisons=0,changes=0,silence=0,held=0,gaps=0,votes=raw_votes,calls=0,
                    delivered=0,slots=0,memory=0,working=0,entries=128,lookups=8)
    last = log['lower']['512']
    stored = sum(q['stored'] for q in last)
    tags = Counter(''.join(log['actions']))
    changes = tags['+']+sum(q['scan_changes'] for q in last)
    silence = tags['=']+sum(q['scan_silences'] for q in last)
    comparisons = (changes+silence+tags['.']+tags['g'])*(4 if name in KNOWN else 5)
    # Persistent logical bits per sender. Temporary variables in Pattern's scan are separate.
    working = 34 if name=='Pattern' else 16+4+2+(4 if name in KNOWN else 5)+2*(name in ADJACENT)
    return dict(raw=24576,reports=8192,packets=4096,bits=12288,
                reads=128 if name=='Pattern' else 4096,writes=stored if name=='First' else 4096,
                comparisons=comparisons,changes=changes,silence=silence,held=tags['.'],gaps=tags['g'],
                votes=4096,calls=4096,delivered=8192,slots=stored,memory=256 if name=='Pattern' else 128,
                working=8*working,entries=64,lookups=16)


def assess(q,truth):
    k = RULES.index(prior.c90.canonical(truth))
    assert q['alive']&(1<<k)
    return dict(unique=int(q['alive'].bit_count()==1),right=int(prior.c90.canonical(q['table'])==RULES[k]),
                stored=q['stored'],remaining=q['alive'].bit_count())


def evaluate(fit,rows,wires,secret,ref,answers,name):
    net,votes,log = fit
    direct = name in DIRECT
    tick = process_time()
    signals = rows[1024:1536] if direct else [send(x,net) for x in rows[1024:1536]]
    guesses = [read(x,net) for x in signals]
    serving = process_time()-tick
    lower,senders = {},[]
    for step,snap in log['lower'].items():
        checks = [assess(q,t) for q,t in zip(snap,secret['lower'],strict=True)]
        lower[step] = prior.add(checks)
        if step=='512':
            senders = [q|z for q,z in zip(snap,checks,strict=True)]
    panels = {}
    for step,stage in log['upper'].items():
        readers = []
        for r,table in enumerate(stage['tables']):
            errors = sum(int(table[pattern(x,net['routes'][r])])!=answers[1024+i][1][r]
                         for i,x in enumerate(signals))
            represented = table
            if not direct:
                a,b = (net['rules'][i]['table'] for i in net['routes'][r])
                represented = bits(table[int(a[k//4]+b[k%4],2)] for k in range(16))
            correct = represented==ref['domains'][r]['truth']
            complete = all(stage['visits'][r])
            readers.append(dict(solved=int(correct and complete),full=int(complete),
                                functional=int(correct),errors=errors))
        panels[step] = dict(**prior.add(readers),live=sum(x.count('0') for x in log['reports'][:int(step)]))
    for j,row in enumerate(readers):
        row.update(votes=votes[j],visits=log['upper']['1024']['visits'][j],table=net['tables'][j])
        assert row['errors']==sum(v[j]!=answers[i+1024][1][j] for i,v in enumerate(guesses))
    effects,log['probes'] = prior.interventions(net,rows,answers,wires,secret,signals,guesses)
    return dict(lower=lower,upper=panels,senders=senders,readers=readers,effects=effects,
                costs=cost(name,log)),serving


def timelines(rows,wires,answers,records):
    """Evaluator-only timestamps and intervening evidence for each Last/Adjacent contrast."""
    result = []
    for j in READERS:
        p = wires['pairs'][j]
        q = wires['pairs'][wires['partners'][j]]
        r = wires['teachers'][j]
        previous = {}
        active = [31,31]
        history = []
        for i,x in enumerate(rows[:512]):
            a,b = pattern(x,p),pattern(x,q)
            y = answers[i][1][r]
            old = previous.get(b)
            previous[b] = i+1,a,y
            if old is None or old[1]==a:
                continue
            t,k,z = old
            flags = [records[name]['actions'][i][j] for name in ('Last','Adjacent')]
            assert (flags[1]=='g')==(t!=i)
            for pos,decision in enumerate(flags):
                if decision in '+=':
                    assert (z!=y)==(answers[i][0][j]!=answers[t-1][0][j])
                    active[pos] &= matching(k,a,z!=y)
            history.append([t,i+1,b,k,a,z,y,*flags,*active])
        for h,name in enumerate(('Last','Adjacent')):
            assert active[h]==records[name]['lower']['512'][j]['alive']
        result.append(history)
    return result


def check_old(old,layout,record):
    past,logs = old
    assert all(past[k]==layout[k] for k in ('wires','secret','ref'))
    assert record['stream']==logs['stream']
    for name,key in PREVIOUS.items():
        now,before = layout['stats'][name],past['stats'][key]
        new,priorlog = record['records'][name],logs['records'][key]
        for k in ('upper','readers','effects'):
            assert now[k]==before[k]
        for k in ('reports','guesses','upper','signals','probes'):
            assert new[k]==priorlog[k]
        for step,snapshot in new['lower'].items():
            for a,b in zip(snapshot,priorlog['lower'][step],strict=True):
                bank = [i for i in range(5) if key!='Known' or i!=3]
                assert a['table']==b['table'] and a['mask']==b['mask']
                assert a['alive']==sum(1<<i for i,n in zip(bank,b['misses'],strict=True) if not n)


def run_layout(job):
    seed,old = job
    rows,wires,secret = prior.problem(seed,None)
    ref,answers = prior.reference(rows,wires,secret)
    records,stats,times = {},{},{}
    for name in ARMS:
        start = process_time()
        fit = train(prior.practice(rows[:1024],wires,secret),wires,name)
        train_cpu = process_time()-start
        tick = process_time()
        stats[name],serving = evaluate(fit,rows,wires,secret,ref,answers,name)
        times[name] = dict(training=train_cpu,serving=serving,diagnostics=process_time()-tick-serving)
        records[name] = fit[2]
        if name not in DIRECT:
            assert records[name]['packets']==records['Last']['packets']
    for field in ('bits','raw','reads','writes','comparisons','votes'):
        assert stats['Last']['costs'][field]==stats['Adjacent']['costs'][field]
    for t in map(str,TEACH):
        for j in READERS:
            p,l,a = [records[n]['lower'][t][j] for n in ('Pattern','Last','Adjacent')]
            assert not p['alive']&~l['alive'] and not l['alive']&~a['alive']
            assert a['word']==l['word']
    traces = timelines(rows,wires,answers,records)
    layout = dict(wires=wires,secret=secret,ref=ref,stats=stats,traces=traces)
    evidence = dict(stream=list(map(bits,rows)),records=records)
    if old is not None:
        check_old(old,layout,evidence)
    return str(seed),layout,evidence,times


def totals(rows):
    return dict(lower={t:prior.add(v['lower'][t] for v in rows) for t in rows[0]['lower']},
                upper={t:prior.add(v['upper'][t] for v in rows) for t in rows[0]['upper']},
                effects=prior.add(x['effects'] for x in rows),costs=prior.add(x['costs'] for x in rows))


def contrast(batch,rival):
    def values(q):
        top = q['upper']['1024']
        result = [top['solved'],-top['errors']]
        if rival not in DIRECT:
            lower = q['lower']['512']
            result = [lower['unique'],lower['right'],*result]
        return result
    pairs = []
    for layout in batch:
        a,b = [values(layout['stats'][n]) for n in ('Last',rival)]
        pairs.append([x-y for x,y in zip(a,b,strict=True)])
    metrics = []
    for row in zip(*pairs,strict=True):
        delta = sum(row)
        metrics.append(dict(delta=delta,more=sum(x>0 for x in row),less=sum(x<0 for x in row),
                            omit=delta>max(row)))
    return dict(metrics=metrics,win=all(m['delta']>0 for m in metrics),stable=all(m['omit'] for m in metrics))


def summarize(layouts,evidence):
    scores,paired = {},{}
    for group,keys in GROUPS.items():
        rows = [layouts[str(k)] for k in keys]
        scores[group] = {m:totals([q['stats'][m] for q in rows]) for m in ARMS}
        paired[group] = {m:contrast(rows,m) for m in ARMS[1:]}
    decision = {m:all(paired[h][m]['win'] for h in ('first','second')) for m in ARMS[1:]}
    counts = Counter(x for e in evidence.values() for x in e['stream'][1024:])
    trained = {x for e in evidence.values() for x in e['stream'][:1024]}
    overlap = dict(other_practice=len(trained.intersection(counts)),other_probes=sum(v>1 for v in counts.values()))
    return dict(groups=GROUPS,arms=ARMS,layouts=layouts,scores=scores,paired=paired,
                decision=decision,overlap=overlap)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--jobs',type=int,default=4)
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base = pinned(args.base)
    old = base['summary']['layouts']
    jobs = [(s,(old[str(s)],base['evidence'][str(s)])) for s in GROUPS['reused']]
    jobs.extend((s,None) for s in GROUPS['first']+GROUPS['second'])
    layouts,records,times = {},{},{}
    with ProcessPoolExecutor(args.jobs) as pool:
        for i,(seed,result,history,cpu) in enumerate(pool.map(run_layout,jobs),1):
            layouts[seed],records[seed],times[seed] = result,history,cpu
            if i%8==0:
                print(i,'of',len(jobs),'layouts complete')
    summary = summarize(layouts,records)
    data = encode(summary)
    page = Path(__file__).with_suffix('.html.in').read_text().replace('@SUMMARY@',data)
    args.out.mkdir(parents=True)
    hashes = []
    for filename,content in [('summary.json',data),('evidence.json',encode(records)),
                             ('resources.json',encode(times)),('comparison.html',page)]:
        buf = (content+'\n').encode()
        (args.out/filename).write_bytes(buf)
        hashes.append(f'{sha256(buf).hexdigest()}  {filename}\n')
    (args.out/'SHA256SUMS').write_text(''.join(hashes))
    print('Decisions',summary['decision'])


if __name__=='__main__':
    main()

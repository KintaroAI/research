"""C105. Which silences are reliable when an upper gate can mask a change?"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from time import process_time

import hidden_logic as c90
from shared_pairs import bits, pattern, encode, read, send, RULES, READERS

GROUPS = dict(reused=tuple(range(10101,10125)), fresh=tuple(range(10501,10525)))
PRIOR = dict(summary='b6e19ce539253bf93e8b79d8c8e479b3b11c4c995fc38d4e7f8b6062f6c4b8cf',
             evidence='a4df0319703423fe70e69952c90b823a6539e3b7bc5cd48129b4b09623e0acd3')
TEACH = (64,128,256,384,512)
PRACTICE = (640,768,896,1024)
EDGES = ((0,1),(0,2),(1,3),(2,3))
DIRECT = ('Direct','Late')
SETS = dict(Visible=['Visible'], All=['All'], Flips=['Flips'], Known=['Known'],
            Offset=['Offset1','Offset2','Offset3'], Draw=['Draw1','Draw2','Draw3'],
            Direct=['Direct'], Late=['Late'])
ARMS = sum(SETS.values(), [])


def pinned(root):
    data = {}
    for key, digest in PRIOR.items():
        buf = (root/(key+'.json')).read_bytes()
        assert sha256(buf).hexdigest() == digest
        data[key] = json.loads(buf)
    return data


def wiring(ring, order):
    pairs = [[p,ring[(j+1)%8]] for j,p in enumerate(ring)]
    routes = [[v,(v+2)%8] for v in order]
    teachers = [next(r for r in READERS if j in routes[r]) for j in READERS]
    partners = [next(k for k in routes[r] if k != j) for j,r in enumerate(teachers)]
    quartets = [pairs[a]+pairs[b] for a,b in routes]
    return dict(pairs=pairs, routes=routes, teachers=teachers, partners=partners, quartets=quartets)


def problem(seed, prior):
    spec, rows = c90.problem(seed, {})
    if prior is not None:
        previous, stream = prior
        assert all(previous[k] == spec[k] for k in spec)
        assert list(map(bits,rows)) == stream
    wires = wiring(spec['ring'],spec['order'])
    gates = Random(f'visible-{seed}').sample(range(8),8)
    secret = dict(lower=[bits(c90.rare(code,t) for t in range(4)) for code in spec['codes']],
                  gates=[bits(c90.rare(code,t) for t in range(4)) for code in gates])
    return rows,wires,secret


def truth(x,wires,secret):
    low = [int(table[pattern(x,p)]) for p,table in zip(wires['pairs'],secret['lower'],strict=True)]
    y = [int(g[pattern(low,route)]) for route,g in zip(wires['routes'],secret['gates'],strict=True)]
    return low,y


def trial(x,wires,secret):
    used = False
    def feedback(guess):
        nonlocal used
        assert not used and len(guess)==8 and set(guess) <= {0,1}
        used = True
        target = truth(x,wires,secret)[1]
        return [int(a==b) for a,b in zip(target,guess,strict=True)]
    yield x,feedback
    assert used


def practice(rows,wires,secret):
    for x in rows:
        yield from trial(x,wires,secret)


class Sender:
    """A teaching packet arrives only when this sender's own input changes."""
    def __init__(self, name, initial, random_key):
        self.name = name
        self.bank = [f for f in RULES if name != 'Known' or f != '0110']
        self.first = self.previous = initial
        self.random_key = random_key
        self.mask = self.changes = self.quota = 0
        self.loss = [0]*len(self.bank)
        self.accepted = [0]*4
        self.pool = [0]*4 if name.startswith('Draw') else []

    def score(self, loss, a, b, flip):
        for i,f in enumerate(self.bank):
            loss[i] += (f[a]!=f[b]) != flip

    def observe(self, cur, flip, other):
        old,self.previous = self.previous,cur
        edge = EDGES.index(tuple(sorted((old,cur))))
        if flip:
            self.mask |= 1 << other
            self.changes += 1
            self.score(self.loss,old,cur,1)
            return '+'
        if self.pool:
            if not self.mask:
                return '.'
            self.pool[edge] += 1
            self.quota += (self.mask >> other) & 1
            return '?'
        if self.name.startswith('Offset'):
            other ^= int(self.name[-1])
        ok = self.name == 'All' or (self.name not in ('Flips','Known') and (self.mask >> other) & 1)
        if not ok:
            return '.'
        self.accepted[edge] += 1
        self.score(self.loss,old,cur,0)
        return '0'

    def snapshot(self):
        loss,accepted = self.loss.copy(),self.accepted.copy()
        if self.pool and self.quota:
            # Counts, not a history of old scenes. Prefix scoring never advances training's RNG.
            selected = Random(self.random_key).sample(range(4),self.quota,counts=self.pool)
            for i in selected:
                accepted[i] += 1
                self.score(loss,*EDGES[i],0)
        rule = self.bank[loss.index(min(loss))]
        oriented = bits(int(value != rule[self.first]) for value in rule)
        return dict(misses=loss, table=oriented, mask=self.mask, changes=self.changes,
                    silence=accepted, pool=self.pool.copy())


def train(stream, wires, name, keys):
    """No hidden tables or labels cross this interface. Logs are write-only for learning."""
    assert name in ARMS
    direct = name in DIRECT
    routes = wires['quartets' if direct else 'routes']
    log = dict(guesses=[], reports=[], signals=[], packets=[[] for _ in range(0 if direct else 8)],
               decisions=[[] for _ in range(0 if direct else 8)], lower={}, upper={})
    votes = [[0]*(16 if direct else 4) for _ in READERS]
    visits = [[0]*len(row) for row in votes]
    net = dict(senders=[] if direct else wires['pairs'], routes=routes, rules=[])
    previous = None
    for t,(x,feedback) in enumerate(stream,1):
        active = t>512 or name=='Direct'
        at = None
        if active:
            source = x if direct else send(x,net)
            if not direct:
                log['signals'].append(bits(source))
            at = [pattern(source,route) for route in routes]
        guess = [int(active and votes[r][at[r]]>0) for r in READERS]
        report = feedback(guess)
        y = [int(a==b) for a,b in zip(guess,report,strict=True)]
        log['guesses'].append(bits(guess))
        log['reports'].append(bits(report))
        if active:
            for r,i in enumerate(at):
                votes[r][i] += 1 if y[r] else -1
                visits[r][i] += 1
        elif not direct:
            inputs = [pattern(x,p) for p in wires['pairs']]
            if t==1:
                units = [Sender(name,v,keys[j]) for j,v in enumerate(inputs)]
            else:
                for j,unit in enumerate(units):
                    if inputs[j]!=unit.previous:
                        teacher = wires['teachers'][j]
                        flip = previous[teacher]^y[teacher]
                        context = pattern(x,wires['pairs'][wires['partners'][j]])
                        choice = unit.observe(inputs[j],flip,context)
                        log['packets'][j].append([t,flip,context])
                        log['decisions'][j].append(choice)
            if t in TEACH:
                snap = [unit.snapshot() for unit in units]
                log['lower'][str(t)] = snap
                if t==512:
                    net['rules'] = snap
        if t in PRACTICE:
            net['tables'] = [bits(int(v>0) for v in row) for row in votes]
            log['upper'][str(t)] = dict(tables=net['tables'], visits=[row.copy() for row in visits])
        previous = y
    assert t==1024
    log['decisions'] = list(map(''.join,log['decisions']))
    return net,votes,log


def projected(observed):
    """Evaluator-only. Sender candidates compatible with all observed teacher rows."""
    compatible = set()
    for f,g in product(RULES,repeat=2):
        outputs = {}
        for (a,b),value in observed.items():
            k = f[a]+g[b]
            if outputs.setdefault(k,value)!=value:
                break
        else:
            compatible.add(f)
    return sorted(compatible)


def reference(rows,wires,secret):
    answers = [truth(x,wires,secret) for x in rows]
    domains,possible,contexts,events = [],[],[],[]
    for r,positions in enumerate(wires['quartets']):
        label = bits(truth(x,wires,secret)[1][r] for x in c90.vectors(positions))
        variants = [len(bank) for bank in c90.solutions(label)]
        assert variants[0]==1
        domains.append(dict(truth=label, partitions=variants))
    for j,p in enumerate(wires['pairs']):
        r = wires['teachers'][j]
        k = wires['partners'][j]
        q = wires['pairs'][k]
        slot = wires['routes'][r].index(j)
        seen = {}
        timeline = []
        for i,x in enumerate(rows[:512]):
            a,b = pattern(x,p),pattern(x,q)
            low,y = answers[i]
            seen[a,b] = y[r]
            if i and a!=old:
                prev,prior = answers[i-1]
                transition = [i+1,old,a,b,prior[r]^y[r],prev[j]^low[j]]
                timeline.append(transition)
            old = a
        events.append(timeline)
        possible.append(projected(seen))
        assert c90.canonical(secret['lower'][j]) in possible[-1]
        gate = secret['gates'][r]
        opts = []
        for h,v in enumerate(secret['lower'][k]):
            base = int(v) << slot
            if gate[base]!=gate[base^(2>>slot)]:
                opts.append(h)
        assert len(opts) in (1,3)
        contexts.append(opts)
    return dict(domains=domains, compatible=possible, enabled=contexts, events=events),answers


def assess_sender(rule,target):
    bad = sum(v for v,(a,b) in zip(rule['silence'],EDGES,strict=True) if target[a]!=target[b])
    scores = rule['misses']
    right = c90.canonical(rule['table'])==c90.canonical(target)
    return dict(right=int(right), tied=int(scores.count(min(scores))>1),
                viable=int(min(scores)==0), unique=int(right and scores.count(0)==1),
                changes=rule['changes'], accepted=sum(rule['silence']), false=bad)


def add(rows):
    total = Counter()
    for row in rows:
        total.update(row)
    return dict(total)


def work(name,log):
    direct = name in DIRECT
    changes = sum(map(len,log['packets']))
    stats = log['lower'].get('512',[])
    yes = sum(q['changes'] for q in stats)
    silent = sum(sum(q['silence']) for q in stats)
    votes = 8192 if name=='Direct' else 4096
    return dict(reports=8192, votes=votes, raw=votes*4 if direct else 16384+2*changes,
                ticks=0 if direct else 8*511, packets=changes, reply_bits=3*changes,
                witnesses=yes, list_checks=(changes-yes if name=='Visible' or name.startswith('Offset')
                                            else sum(sum(q['pool']) for q in stats)),
                comparisons=(yes+silent)*(4 if name=='Known' else 5),
                random_draws=silent if name.startswith('Draw') else 0,
                calls=0 if direct else 4096, deliveries=0 if direct else 8192,
                entries=128 if direct else 64, lookups=8 if direct else 16)


def interventions(net,rows,answers,wires,secret,signals,predictions):
    out = dict(conflicts=0,joint=0,active=0,missed=0,excess=0,off_route=0)
    history = []
    if net['rules']:
        for z,x in enumerate(rows[1536:]):
            i = 1024+z
            low,y = answers[i]
            guess,signal = predictions[z],signals[z]
            swapped = read(send(x,net),net)
            other = answers[i+512][1]
            for r in READERS:
                if y[r]!=other[r]:
                    out['conflicts'] += 1
                    out['joint'] += y[r]==guess[r] and other[r]==swapped[r]
            changes = []
            for j in READERS:
                changed = signal.copy()
                changed[j] ^= 1
                new = read(changed,net)
                changes.append(bits(new))
                for r,(a,b) in enumerate(wires['routes']):
                    seen = new[r]!=guess[r]
                    if j not in (a,b):
                        out['off_route'] += seen
                        continue
                    expected = y[r]!=int(secret['gates'][r][2*(low[a]^(j==a))+(low[b]^(j==b))])
                    out['active'] += expected
                    out['missed'] += expected and not seen
                    out['excess'] += seen and not expected
            history.append([bits(signal),bits(swapped),*changes])
    digest = sha256(encode([list(map(bits,predictions)),history]).encode()).hexdigest()
    return out,digest


def evaluate(fit,rows,wires,secret,ref,answers,name):
    net,votes,log = fit
    direct = name in DIRECT
    start = process_time()
    signals = rows[1024:1536] if direct else [send(x,net) for x in rows[1024:1536]]
    guesses = [read(x,net) for x in signals]
    serving = process_time()-start
    checks = {}
    for step,rules in log['lower'].items():
        checks[step] = add(assess_sender(q,y) for q,y in zip(rules,secret['lower'],strict=True))
    senders = [q | assess_sender(q,secret['lower'][j]) for j,q in enumerate(net['rules'])]
    by_class = {}
    for v in (1,3):
        entries = [dict(count=1, **assess_sender(q,secret['lower'][j]))
                   for j,q in enumerate(net['rules']) if len(ref['enabled'][j])==v]
        by_class[str(v)] = add(entries)
    panels = {}
    for step,snap in log['upper'].items():
        results = []
        for r,table in enumerate(snap['tables']):
            codes = [pattern(x,net['routes'][r]) for x in signals]
            errors = sum(int(table[k])!=answers[i+1024][1][r] for i,k in enumerate(codes))
            if direct:
                function = table
            else:
                a,b = net['routes'][r]
                function = bits(table[int(net['rules'][a]['table'][k//4]+net['rules'][b]['table'][k%4],2)]
                                for k in range(16))
            full = all(snap['visits'][r])
            good = function==ref['domains'][r]['truth']
            results.append(dict(full=int(full), functional=int(good), solved=int(full and good), errors=errors))
        panels[step] = dict(**add(results), live=sum(v.count('0') for v in log['reports'][:int(step)]))
    final = []
    for r,table in enumerate(net['tables']):
        row = dict(**results[r], table=table, votes=votes[r], visits=log['upper']['1024']['visits'][r])
        assert row['errors']==sum(x[r]!=answers[i+1024][1][r] for i,x in enumerate(guesses))
        final.append(row)
    effects,log['probes'] = interventions(net,rows,answers,wires,secret,signals,guesses)
    return dict(senders=senders,readers=final,lower=checks,upper=panels,classes=by_class,
                effects=effects,costs=work(name,log)),serving


def run_layout(job):
    seed,prior = job
    rows,wires,secret = problem(seed,prior)
    ref,answers = reference(rows,wires,secret)
    traces,stats,times = {},{},{}
    for name in ARMS:
        keys = [f'draw-{seed}-{j}-{name[-1]}' for j in READERS] if name.startswith('Draw') else [None]*8
        tick = process_time()
        fit = train(practice(rows[:1024],wires,secret),wires,name,keys)
        cost = process_time()-tick
        start = process_time()
        scores,serving = evaluate(fit,rows,wires,secret,ref,answers,name)
        times[name] = dict(training=cost,serving=serving,diagnostics=process_time()-start-serving)
        stats[name],traces[name] = scores,fit[2]
        if name not in DIRECT:
            assert traces[name]['packets']==traces['Visible']['packets']
            assert not scores['effects']['off_route']
        if name.startswith('Draw'):
            for t in map(str,TEACH):
                assert all(sum(a['silence'])==sum(b['silence']) and a['changes']==b['changes']
                           for a,b in zip(traces[name]['lower'][t],traces['Visible']['lower'][t],strict=True))
            assert scores['costs']['comparisons']==stats['Visible']['costs']['comparisons']
    for j,q in enumerate(stats['Visible']['senders']):
        assert not q['false'] and q['viable']
        assert q['mask'] & ~sum(1<<b for b in ref['enabled'][j])==0
    return str(seed),dict(wires=wires,secret=secret,ref=ref,stats=stats),dict(stream=list(map(bits,rows)),
        records=traces),times


def totals(batch):
    return dict(lower={t:add(x['lower'][t] for x in batch) for t in batch[0]['lower']},
                upper={t:add(x['upper'][t] for x in batch) for t in batch[0]['upper']},
                classes={v:add(x['classes'][v] for x in batch) for v in ('1','3')},
                effects=add(x['effects'] for x in batch),costs=add(x['costs'] for x in batch))


def contrast(batch,methods):
    def features(q):
        step = q['upper']['1024']
        values = [step['solved'],-step['errors']]
        if methods[0] not in DIRECT:
            values.insert(0,q['lower']['512']['right'])
        return values
    differences = []
    for layout in batch:
        run = layout['stats']
        scores = list(map(sum,zip(*(features(run[m]) for m in methods),strict=True)))
        differences.append([len(methods)*v-z for v,z in zip(features(run['Visible']),scores,strict=True)])
    metrics = []
    for values in zip(*differences,strict=True):
        total = sum(values)
        metrics.append(dict(total=total,better=sum(v>0 for v in values),worse=sum(v<0 for v in values),
                            omit=total>max(values)))
    return dict(metrics=metrics,win=all(m['total']>0 for m in metrics),stable=all(m['omit'] for m in metrics))


def summarize(layouts,records):
    scores,paired = {},{}
    for g,group in GROUPS.items():
        batch = [layouts[str(k)] for k in group]
        scores[g] = {n:totals([l['stats'][n] for l in batch]) for n in ARMS}
        paired[g] = {n:contrast(batch,members) for n,members in SETS.items() if n!='Visible'}
    passed = {n:all(paired[g][n]['win'] for g in GROUPS) for n in paired['fresh']}
    passed['complete'] = all(passed[n] for n in ('All','Flips','Offset','Draw')) and all(
        s['Visible']['lower']['512']['false']==0 for s in scores.values())
    tests = Counter(raw for item in records.values() for raw in item['stream'][1024:])
    practice_set = set(raw for item in records.values() for raw in item['stream'][:1024])
    overlap = dict(other_practice=len(practice_set.intersection(tests)),other_probes=sum(v>1 for v in tests.values()))
    return dict(groups=GROUPS,families=SETS,layouts=layouts,scores=scores,paired=paired,
                decision=passed,overlap=overlap)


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
    old = pinned(args.base)
    jobs = [(k,(old['summary']['layouts'][str(k)],old['evidence'][str(k)]['stream'])) for k in GROUPS['reused']]
    jobs.extend((k,None) for k in GROUPS['fresh'])
    layouts,records,times = {},{},{}
    with ProcessPoolExecutor(args.jobs) as executor:
        for i,(seed,result,history,cpu) in enumerate(executor.map(run_layout,jobs),1):
            layouts[seed],records[seed],times[seed] = result,history,cpu
            if i%6==0:
                print(i,'of',len(jobs),'layouts complete')
    summary = summarize(layouts,records)
    data = encode(summary)
    page = Path(__file__).with_suffix('.html.in').read_text().replace('@SUMMARY@',data)
    args.out.mkdir(parents=True)
    manifest = []
    for filename,content in [('summary.json',data),('evidence.json',encode(records)),
                             ('resources.json',encode(times)),('comparison.html',page)]:
        buf = (content+'\n').encode()
        (args.out/filename).write_bytes(buf)
        manifest.append(f'{sha256(buf).hexdigest()}  {filename}\n')
    (args.out/'SHA256SUMS').write_text(''.join(manifest))
    print('Decisions',summary['decision'])


if __name__ == '__main__':
    main()

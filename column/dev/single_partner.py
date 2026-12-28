"""C66. Use the same XOR targets with and without duplicate senders."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import comb, sqrt
from pathlib import Path
from random import Random
from time import process_time

import parity_links as prior
from parity_links import base, four, POLICIES

PINS = {'summary':'b1b4f0e48a414f0e1052ca11821458c12409117ed6328372578d12edc13a97b9',
        'evidence':'c6534bcf620ed8cf82ad309e23af0a71c6352add315c616417aee7e44a698113'}
BLOCKS = dict(earlier=(6501,6502),fresh=(6601,6602))
TASKS = ('Aligned','Independent','Hidden')
TIMES = (128,256,384,640)


def population():
    """Population contrasts. Learners use empirical means and absolute values."""
    q = comb(22,11)/2**22
    double = (comb(21,10)+comb(21,11))/2**21
    return dict(pivotal=q,none=0.,single=32*q,double=32*double,
                sd=sqrt(128*(1-q*q))/4,unrelated=0.)


def independent(seed, layout, hidden):
    rng = Random(f'learn-{seed}')
    for _ in range(640):
        draw = [rng.randrange(32) for _ in range(32)]
        x,_ = base.scene(draw,layout,False,False,False,False)
        ring = [int(z<16) for z in draw[24:]] if hidden else [x[k] for k in layout[:8]]
        yield x,[a^b for a,b in zip(ring,ring[1:]+ring[:1])]


def discovery(rows, layout, records):
    """Evaluator interventions on one frozen history. They never change a list."""
    details = []
    for j in range(8):
        scores = records['Adjusted']['scores'][j]['Adjusted']
        rank = sorted(range(24),key=scores.__getitem__,reverse=True)
        a,b = j,(j+1)%8
        pair = []
        for first,second in ((a,b),(b,a)):
            i,k,copy = layout[first],layout[second],layout[second+8]
            bins = {key:[[0]*4,[0]*4] for key in ('none','single','double')}
            contrast = pivotal = 0
            for x,y in rows[:128]:
                rest = sum(x)-x[i]-x[k]
                pivotal += rest==11
                high = rest+x[k]>=12
                contrast += (1 if high==x[k] else -1)
                flags = dict(none=rest>11,single=high,double=rest-x[copy]+2*x[k]>=12)
                for key,flag in flags.items():
                    bins[key][flag][2*x[i]+y[j]] += 1
            values = {key:sum(map(base.weigh,groups)) for key,groups in bins.items()}
            assert values['single']==scores[i]
            pair.append(dict(sender=i,partner=k,rank=rank.index(i)+1,pivotal=pivotal,
                             contrast=contrast/4,**values))
        other = [scores[h] for h in rank if h not in (layout[a],layout[b])]
        details.append(dict(pair=pair,mean_other=sum(other)/22,third_other=other[2],
                            tie=scores[rank[3]]==scores[rank[4]]))
    return details


def progress(rec, layout, probe, hidden):
    """Use the next pre-feedback state at early checkpoints and saved final votes."""
    frozen, stable = {str(t):[] for t in TIMES}, []
    for j,history in enumerate(rec['trace']):
        states = [[ids[0],votes,low,majority] for ids,votes,low,majority in history]
        states.append(rec['snapshots']['640'][j])
        assert states[384] == rec['snapshots']['384'][j]
        for t in TIMES:
            frozen[str(t)].append(sum(base.answers(x,y[j],states[t])[0] for x,y in probe))
        pair = {layout[j],layout[(j+1)%8]}
        settle = None
        if not hidden:
            for t,state in enumerate(states[128:]):
                if set(base.PAIRS[state[0]]) != pair or state[1] != '0110':
                    settle = None
                elif settle is None:
                    settle = t
        stable.append(settle)
    return dict(frozen=frozen,stable=stable)


def trial(spec):
    seed, task = spec
    hidden = task=='Hidden'
    cfg = four.setup(seed)
    layout = cfg['layout']
    probe = list(prior.generate(seed,layout,'Hidden' if hidden else 'Fair',(False,False)))
    if task=='Aligned':
        _,summary,case,cpu = prior.trial((seed,'Fair'))
        assert case['tests']['broken_fair']==base.encode(probe)
    else:
        rows = list(independent(seed,layout,hidden))
        probes = dict(broken_fair=probe)
        stats, calls, records, cpu = {}, {}, {}, {}
        for arm in POLICIES:
            start = process_time()
            rec = prior.delayed(cfg,rows) if arm=='Lag' else four.train(arm,cfg,rows,False)
            cpu[arm] = process_time()-start
            records[arm] = rec
            stats[arm], calls[arm] = prior.evaluate(rec,cfg,rows,probes,task)
            for j,r in enumerate(stats[arm]['receivers']):
                r['alias'] = None
                if arm!='Wide':
                    assert rec['trace'][j][:128]==records['Adjusted']['trace'][j][:128]
        summary = dict(stats=stats,checks=prior.comparisons(stats,calls),
                       diagnostics=[] if hidden else discovery(rows,layout,records))
        case = dict(config=cfg,training=base.encode(rows),tests=dict(broken_fair=base.encode(probe)),
                    records=records)
    extra = {arm:progress(r,layout,probe,hidden) for arm,r in case['records'].items()}
    print(seed,task,'complete',flush=True)
    return f'{seed}-{task}',dict(summary,progress=extra),case,cpu


def decisions(cases):
    def retained(row):
        return sum(item['retained'] for item in row['receivers'])
    def wins(rows,other):
        checks = [r['checks']['Adjusted'][other] for r in rows]
        def errors(arm,key):
            return sum(r['stats'][arm][key]['errors'] for r in rows)
        def final(arm):
            return sum(sum(r['progress'][arm]['frozen']['640']) for r in rows)
        return (sum(x['left'] for x in checks)<sum(x['right'] for x in checks)
                and errors('Adjusted','broken')<errors(other,'broken')
                and final('Adjusted')<final(other))
    result = {}
    for block,seeds in BLOCKS.items():
        aligned,single,hidden = ([cases[f'{s}-{task}'] for s in seeds] for task in TASKS)
        def count(rows,arm):
            return sum(retained(r['stats'][arm]) for r in rows)
        previous = sum(abs(v) for r in aligned for pair in r['diagnostics'] for op in pair
                       for v in op['signed']['Adjusted'])
        measured = {k:sum(op[k] for r in single for a in r['diagnostics'] for op in a['pair'])
                    for k in ('none','single','double')}
        multiplicity = (measured['none']<measured['single']<measured['double'] and
                        measured['single']<previous and count(single,'Adjusted')<count(aligned,'Adjusted'))
        def advantage(other):
            return count(single,'Adjusted')>count(single,other) and wins(single,other)
        result[block] = dict(multiplicity=multiplicity,
            directional=all(advantage(k) for k in ('Lag','Raw')),
            hidden=all(wins(hidden,k) for k in ('Lag','Raw')))
    rows = [cases[f'{s}-Independent'] for seeds in BLOCKS.values() for s in seeds]
    beats = {k:all(wins([r],k) for r in rows) for k in POLICIES if k!='Adjusted'}
    enough = all(retained(r['stats']['Adjusted'])>=max(6,retained(r['stats']['Raw'])+1) for r in rows)
    return dict(blocks=result,beats=beats,adopt=enough and beats['Raw'],
                directional=all(r['directional'] for r in result.values()) and
                            not all(r['hidden'] for r in result.values()),
                multiplicity=all(r['multiplicity'] for r in result.values()))


def viewer(report,cases):
    charts = {}
    for name,item in cases.items():
        result = report['cases'][name]
        methods = {}
        for arm,rec in item['records'].items():
            frames = [[[ids[0],table] for ids,table,*_ in history[128:]] for history in rec['trace']]
            methods[arm] = dict(links=rec['links'],frames=frames)
        charts[name] = dict(layout=item['config']['layout'],rows=item['training'][128:],
                            scores=result,methods=methods)
    html = Path(__file__).with_suffix('.html.in').read_text()
    return html.replace('__DATA__',base.data(charts)).replace('__PAIRS__',base.data(base.PAIRS))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    anchors = {}
    for key,digest in PINS.items():
        raw = (args.base/(key+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==digest
        pinned = json.loads(raw)
        anchors[key] = {s:(pinned['cases'] if key=='summary' else pinned)[f'{s}-Fair']
                        for s in BLOCKS['earlier']}
    seeds = [s for group in BLOCKS.values() for s in group]
    scores, cases, cpu = {}, {}, {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for name,result,item,times in pool.map(trial,[(s,k) for s in seeds for k in TASKS]):
            scores[name], cases[name], cpu[name] = result,item,times
    for s in seeds:
        aligned,independent_case,hidden = (cases[f'{s}-{k}'] for k in TASKS)
        if s in BLOCKS['earlier']:
            assert aligned==anchors['evidence'][s]
            row = scores[f'{s}-Aligned']
            assert {k:v for k,v in row.items() if k!='progress'}==anchors['summary'][s]
        assert aligned['tests']['broken_fair']==independent_case['tests']['broken_fair']
        assert aligned['training'][384:]==independent_case['training'][384:]
        for x,y,z in zip(*(c['training'] for c in (aligned,independent_case,hidden)),strict=True):
            assert x[24:]==y[24:] and y[:24]==z[:24]
            assert all(x[h]==y[h] for h in aligned['config']['layout'][:8])
    report = dict(cases=scores,decision=decisions(scores),population=population())
    files = {'summary.json':json.dumps(report,indent=2,allow_nan=False)+'\n',
             'evidence.json':base.data(cases)+'\n','cpu.json':json.dumps(cpu,indent=2)+'\n',
             'comparison.html':viewer(report,cases)}
    args.out.mkdir(parents=True)
    checksums = []
    for name,content in files.items():
        (args.out/name).write_text(content)
        checksums.append(f'{sha256(content.encode()).hexdigest()}  {name}\n')
    (args.out/'SHA256SUMS').write_text(''.join(checksums))
    print('C65 fair cases matched',report['population'],report['decision'])


if __name__=='__main__':
    main()

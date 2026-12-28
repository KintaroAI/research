"""C81 self-review. Reconstruct clean and changed functions before replaying the recorded reports."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import check_local_readiness as prior
from check_local_readiness import check,forecasts

N = range(8)
ARMS = ('Readers','Direct','Lag','Frozen')
LAYOUTS = dict(archive=['7401','7402','7901','7902','8001','8002','8003','8004'],fresh=['8101','8102'])
PINS = {'summary':'bf666c232dd079ea9a51bf546a3e377a3c29781d4904e924acb27a732593526f',
        'evidence':'5b3a8be71f587a3a5d09eb5bc5abe59d8f9a76d0656ed2edad04c8e4917518f4'}


def anchors(folder):
    data = {}
    for k,digest in PINS.items():
        content = (folder/(k+'.json')).read_bytes()
        assert sha256(content).hexdigest()==digest
        data[k] = json.loads(content)
    out = {}
    for seed in LAYOUTS['archive']:
        score = data['summary']['cases'][seed]['stats']['Ready']
        assert all(score['blocks'][-1]['paths'])
        original = data['evidence'][seed]
        original['records'] = dict(Ready=original['records']['Ready'])
        out[seed] = original
    return out


def prepare(seed,item):
    """Rebuild the C80 start with signed counts, including both fresh pretrains."""
    rows,_ = prior.regenerate(seed,item)
    record = item['records']['Ready']
    logs = record['logs']
    assert len(logs)==16 and len(rows)==len(record['messages'])==2048
    states = []
    bottom = []
    clock = [None]*8
    budget = Counter(upper=0,bottom=0,feedback=16384,calls=32768,peak=48,frozen=0,
                     senders=393216,sorts=0,support=0,created=0,readiness=0)
    for j,h in enumerate(logs[:8]):
        stop = next((128*n for n,v in enumerate(h['blocks'],1) if v['ready']),None)
        assert stop==record['stops'][j] and h['start']==0
        end = stop or 2048
        _,timeline,cost = prior.replay(h,[r[0] for r in rows[:end]],item['initial'][j],j,True)
        budget.update(cost)
        budget.update(bottom=end,frozen=2048-end)
        clock[item['assignment'][j]] = stop if end<2048 else None
        states.append(timeline[-1])
    inverse = [item['mapping'].index(k) for k in range(24)]
    for t,(x,truth,extra) in enumerate(rows):
        live = []
        for j,log in enumerate(logs[:8]):
            if t<len(log['trace']):
                pairs,*rest = log['trace'][t]
                live.append([pairs[0],*rest])
            else:
                live.append(states[j])
        msg = forecasts(live,x)
        assert msg==list(map(int,record['messages'][t]))
        bottom.append([(msg+extra)[p] for p in inverse]+truth)
    for j,h in enumerate(logs[8:]):
        assert h['start']==clock[j]
        stream = bottom[(clock[j] or 2048):]
        _,timeline,cost = prior.replay(h,stream,item['upper'][j],j,False)
        budget.update(cost)
        budget.update(upper=len(stream))
        states.append(timeline[-1] if stream else None)
    assert dict(budget)==record['costs']
    return states


def diagnostic(top,slots):
    """Enumerate using a direct cyclic edge difference, then check actual predictions."""
    result = []
    index = [slots.index(i) for i in range(24)]
    def decode(vec):
        padded = vec+[0]*16
        return forecasts(top,[padded[i] for i in index])
    vectors = [[int(b) for b in f'{i:08b}'] for i in range(256)]
    for ring in (range(0,8,2),range(1,8,2)):
        for k in range(16):
            active = {j for j,b in zip(ring,f'{k:04b}',strict=True) if b=='1'}
            misses = {j for j in N if (j in active)!=((j+2)%8 in active)}
            flags = {j for j in N if j in misses and (j-2)%8 in misses}
            equal = active^flags in (set(),set(ring))
            def text(bits):
                return ''.join('1' if j in bits else '0' for j in N)
            result.append(dict(errors=text(active),misses=text(misses),flags=text(flags),
                               exact=active==flags,restored=equal))
            for bits in vectors:
                original = decode(bits)
                sent = [v^int(j in active) for j,v in enumerate(bits)]
                assert decode(sent)==[v^int(j in misses) for j,v in enumerate(original)]
                flipped = [v^int(j in flags) for j,v in enumerate(sent)]
                assert (original==decode(flipped))==equal
    return result


def dataset(seed,key,layout,known,saved):
    rng = Random('feedback-'+seed+'-'+key)
    changed = key!='static'
    pairs = [[layout[i],layout[(i+1)%8]] for i in N]
    before = 1280
    update = None
    if changed:
        j = int(key)
        before = rng.randrange(1,129)
        keep = 1-rng.randrange(2)
        update = sorted([pairs[j][keep],layout[8+rng.randrange(16)]])
        assert saved['change']==dict(j=j,after=before,pair=update)
    else:
        assert saved['change'] is None
    rows = []
    assert len(saved['data'])==1792
    for i,line in enumerate(saved['data']):
        while True:
            x = tuple(rng.randrange(2) for _ in range(24))
            if x not in known:
                break
        known.add(x)
        extra = [rng.randrange(2) for _ in range(16)]
        assert list(map(int,line))==list(x)+extra
        if i==before and changed:
            pairs[j] = update
        lower = [int(x[a]!=x[b]) for a,b in pairs]
        # Evaluate the two constituent pairs directly on the raw vector.
        target = [sum(x[h] for h in pairs[k]+pairs[(k+2)%8])%2 for k in N]
        rows.append((list(x),extra,lower,target))
    return rows


def reconstruct(rec,arm,rows,change,item,states):
    logs = rec['logs']
    assert len(logs)==8 and all(len(rec[k])==1280 for k in ('messages','outputs','flags'))
    wakes = [None]*8
    previous = [None]*8
    updates = [[] for _ in N]
    targets = [[] for _ in N]
    offset = change['after'] if change else 1280
    focus = change['j'] if change else None
    affected = {focus,(focus-2)%8} if change else set()
    inversion = [item['mapping'].index(i) for i in range(24)]
    live,test = [],[]
    lower_damage = high_damage = early = ties = end_ties = wrong = 0
    for i,(x,extra,y,z) in enumerate(rows):
        current = states[:8]
        active = set()
        for j,t in enumerate(wakes):
            if t is None:
                continue
            if t+1024<=i:
                current[j] = logs[j]['blocks'][-1]['state']
            elif i<1280:
                active.add(j)
                ids,*rest = logs[j]['trace'][i-t]
                current[j] = [ids[0],*rest]
            else:
                raise AssertionError('Incomplete training window')
        sent = forecasts(current,x)
        upper = forecasts(states[8:],[(sent+extra)[p] for p in inversion])
        low_miss = {j for j in N if sent[j]!=y[j]}
        high_miss = {j for j in N if upper[j]!=z[j]}
        if i<1280:
            assert sent==list(map(int,rec['messages'][i]))
            assert upper==list(map(int,rec['outputs'][i]))
            flagged = {j for j in N if high_miss.issuperset({j,(j-2)%8})}
            assert [int(j in flagged) for j in N]==list(map(int,rec['flags'][i]))
            wrong += len(flagged.symmetric_difference(low_miss))
            for j in N:
                inferred = int(sent[j]!=(j in flagged))
                if j in active:
                    teaching = dict(Direct=y[j],Readers=inferred,Lag=previous[j])[arm]
                    updates[j].append(x+[teaching])
                    targets[j].append(teaching)
                elif arm!='Frozen' and j in flagged and wakes[j] is None:
                    wakes[j] = i+1
                previous[j] = inferred
        if i<offset:
            early += len(high_miss)
            lower_damage += len(low_miss)
            continue
        high_damage += len(high_miss-affected)
        lower_damage += len(low_miss-{focus})
        if change:
            error = [int(j in high_miss) for j in (focus,(focus-2)%8)]
            tied = prior.prev.audit.score(current[focus],x+y,focus)[1]
            if i<1280:
                live.extend(error)
                ties += tied
            else:
                test.extend(error)
                end_ties += tied
    created = ranks = 0
    for j,log in enumerate(logs):
        assert set(log)=={'trace','blocks','wake','targets'}
        assert log['wake']==wakes[j] and log['targets']==targets[j]
        if not updates[j]:
            assert log['trace']==log['blocks']==[]
            continue
        assert len(updates[j])==1024
        _,_,cost = prior.replay(log,updates[j],item['initial'][j],0,False)
        created += cost['created']
        ranks += cost['sorts']
    peak = max(sum(t is not None and t<=i<t+1024 for t in wakes) for i in range(1280))*6
    n = sum(map(len,targets))
    counts = dict(updates=n,train=2*n,frozen=20480-n,upper_feedback=10240,returned=20480,
                  direct=n if arm=='Direct' else 0,senders=24*n,ranks=ranks,peak=peak,created=created)
    assert rec['costs']==counts
    def exact(state):
        return state[1]=='0110' and tuple(change['pair'])==check.PAIRS[state[0]]
    blocks = []
    result = lag = stable = None
    if change:
        if wakes[focus]:
            lag = wakes[focus]-offset
        result = exact(current[focus])
        for h in logs[focus]['blocks']:
            row = h['state']
            blocks.append(dict(pair=list(check.PAIRS[row[0]]),votes=row[1],exact=exact(row)))
        for i in reversed(range(len(blocks))):
            if not blocks[i]['exact']:
                break
            stable = 128*(1+i)
    false = sum(t is not None and (j!=focus or t<=offset) for j,t in enumerate(wakes))
    summary = dict(wakes=wakes,false=false,delay=lag,stable=stable,blocks=blocks,
                   exact=result,inference=wrong,before=early,other=high_damage,other_lower=lower_damage,
                   changed_ties=ties,test_ties=end_ties,live=sum(live),test=sum(test),
                   late=sum(live[-512:]),costs=counts)
    return summary,dict(live=live,test=test)


def verify(seed,item,layout,saved,times):
    if item is None:
        item = saved['fresh']
        assert 0<times['ready']<float('inf')
    else:
        assert times['ready'] is None and saved['fresh'] is None
    mapping = item['mapping']
    states = prepare(seed,item)
    valid = []
    for q,row in enumerate(states):
        lower = q<8
        slots = item['layout'] if lower else mapping
        expected = {slots[q%8],slots[(q+(1 if lower else 2))%8]}
        valid.append(row is not None and set(check.PAIRS[row[0]])==expected and row[1]=='0110')
    assert layout['ok']==valid and layout['mapping']==mapping and layout['states']==states
    assert layout['start']==item['records']['Ready']['costs']
    if not all(valid):
        assert seed in LAYOUTS['fresh'] and layout['cases']==saved['cases']==times['cases']=={}
        return Counter()
    assert layout['pairs']==[list(check.PAIRS[q[0]]) for q in states]
    assert layout['readers']==[sorted([j,(j-2)%8]) for j in N]
    assert diagnostic(states[8:],mapping)==layout['cycles']
    result = Counter(masks=8192)
    known = {tuple(map(int,r[:24])) for r in item['lower']}
    for batch in item['sources'].values():
        known.update(tuple(map(int,r[i:i+24])) for r in batch for i in (0,24))
    names = list(map(str,N))+['static']
    assert set(names)==set(saved['cases'])==set(layout['cases'])==set(times['cases'])
    for key in names:
        case = saved['cases'][key]
        rows = dataset(seed,key,item['layout'],known,case)
        run = case['records']
        assert set(times['cases'][key])==set(run)==set(ARMS)
        match = all(run['Readers'][k]==run['Direct'][k] for k in ('logs','messages','outputs','flags'))
        compared = {}
        stats = {}
        for arm in ARMS:
            assert 0<times['cases'][key][arm]<float('inf')
            stats[arm],errors = reconstruct(run[arm],arm,rows,case['change'],item,states)
            u = stats[arm]['costs']
            result.update(train=u['train'],frozen=u['frozen'],flags=10240,
                          test=8192,direct=u['direct'],updates=u['updates'])
            if arm=='Readers':
                reference = errors
                continue
            if arm!='Frozen':
                assert stats[arm]['wakes']==stats['Readers']['wakes']
                assert u['updates']==stats['Readers']['costs']['updates']
            compared[arm] = {}
            for k,err in errors.items():
                pairs = Counter(zip(err,reference[k],strict=True))
                compared[arm][k] = dict(saved=pairs[1,0],lost=pairs[0,1])
        assert layout['cases'][key]==dict(change=case['change'],stats=stats,match=match,comparisons=compared)
    return result


def decisions(layouts):
    out = {}
    for group,seeds in LAYOUTS.items():
        single = []
        clean = complete = True
        for seed in seeds:
            for run in layouts[seed]['cases'].values():
                arms = run['stats']
                clean &= run['match']
                for row in arms.values():
                    clean &= sum(row[k] for k in ('inference','false','before','other','other_lower'))==0
                if run['change'] is not None:
                    single.append(run)
                    complete &= arms['Readers']['delay'] is not None and arms['Readers']['costs']['updates']==1024
        scores = {}
        for arm in ARMS:
            totals = Counter()
            for c in single:
                for k in ('exact','live','late','test'):
                    totals[k] += c['stats'][arm][k]
            scores[arm] = {k:totals[k] for k in ('exact','live','late','test')}
        n = len(single)
        a = scores['Readers']
        enough = a['exact']>=7*n/8 and a['late']<=512*n/5 and a['test']<=1024*n/10
        improves = all(a[key]<min(scores[arm][key] for arm in ('Frozen','Lag')) for key in ('test','live'))
        verdict = 'pass' if clean and complete and enough and improves else 'fail'
        if n!=len(seeds)*8:
            verdict = 'inconclusive'
        out[group] = dict(n=n,denominator=sum(2560-2*c['change']['after'] for c in single),
                          clean=clean,complete=complete,scores=scores,verdict=verdict)
    return out


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('base','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args()
    archive = anchors(args.base)
    files = {}
    for line in (args.out/'SHA256SUMS').read_text().splitlines():
        checksum,name = line.split()
        assert name in ('summary.json','evidence.json','resources.json','comparison.html') and name not in files
        data = (args.out/name).read_bytes()
        assert sha256(data).hexdigest()==checksum
        files[name] = json.loads(data) if name.endswith('.json') else data.decode()
    assert len(files)==4
    report,logs,cpu = (files[k+'.json'] for k in ('summary','evidence','resources'))
    embedded = json.JSONDecoder().raw_decode(files['comparison.html'].split('const DATA=',1)[1])[0]
    assert report==embedded
    layouts = report['layouts']
    seeds = LAYOUTS['archive']+LAYOUTS['fresh']
    assert set(seeds)==set(logs)==set(layouts)==set(cpu)
    count = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = [pool.submit(verify,s,archive.get(s),layouts[s],logs[s],cpu[s]) for s in seeds]
        for key,job in zip(seeds,jobs,strict=True):
            count.update(job.result())
            print(key,'verified',flush=True)
    assert report['decision']==decisions(layouts)
    print('Verified C80 initial states, all reports, wake dates, learning, masks, scores, gates and viewer',
          dict(count))


if __name__=='__main__':
    main()

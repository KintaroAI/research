"""C80 self-review with signed histograms, direct four-bit targets and separate clocks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from check_concurrent_messages import check,prev,forecasts

BLOCKS = [('earlier',['7401','7402','7901','7902']),('fresh',['8001','8002','8003','8004'])]
ARMS = ('Ready','Yoked','Staged','Concurrent')
PINS = {'summary':'9374077599e054a9408d452e02844b90029a5a3575cc2e1b91972bef5a8cd122',
        'evidence':'744cf41030f56c9acf45294686ac43124c60d377d67986864cc334cebc7b859c'}
N = range(8)


def regenerate(seed,item):
    cfg = prev.old.config(seed)
    order = cfg['layout']
    assert item['layout']==order and item['initial']==cfg['fixed']
    assert item['upper']==prev.old.config('top-'+seed)['fixed']
    assert item['mapping']==Random('message-slots-'+seed).sample(range(24),24)
    assert item['assignment']==Random('budget-'+seed).sample(range(8),8)
    def labels(raw,width):
        return [sum(raw[order[(j+h)%8]] for h in range(width))%2 for j in N]
    def row(x,extras):
        return x+labels(x,2),labels(x,4),extras
    known = set()
    rng = Random('learn-'+seed)
    noise = Random('concurrent-fill-'+seed)
    rows = []
    for i in range(1024):
        draw = [int(rng.randrange(32)<16) for _ in range(32)]
        x = [draw[order.index(k)] for k in range(24)]
        known.add(tuple(x))
        obs = row(x,[noise.randrange(2) for _ in range(16)])
        assert obs[0]==list(map(int,item['lower'][i])) and obs[2]==list(map(int,item['extras'][i]))
        rows.append(obs)
    batches = {}
    for stage in ('practice','recipient','donor'):
        rng = Random('upper-'+seed+'-'+stage)
        saved = item['sources'][stage]
        assert len(saved)==(1024 if stage=='practice' else 512)
        batches[stage] = []
        for text in saved:
            pair = []
            while len(pair)<2:
                bits = [rng.randrange(2) for _ in range(24)]
                if tuple(bits) not in known:
                    known.add(tuple(bits))
                    pair.append(bits)
            z = [rng.randrange(2) for _ in range(16)]
            assert list(map(int,text))==pair[0]+pair[1]+z
            batches[stage].append(row(pair[0],z))
    return rows+batches['practice'],batches


def digest(bank):
    encoded = json.dumps([v.record(k) for k,v in bank.items()],separators=(',',':')).encode()
    return sha256(encoded).hexdigest()


def replay(log,rows,slots,j,lower):
    bank = {k:prev.Ballot() for k in check.bank_ids(slots)}
    def state():
        k = max(bank,key=lambda z:bank[z].priority)
        c = bank[k]
        return [k,c.votes(),not c.priority[0],int(majority>0)]
    majority = 0
    cost = Counter(created=6 if rows else 0)
    states = [state()]
    events = []
    assert len(log['blocks'])*128==len(rows)
    for i,(entry,r) in enumerate(zip(log['trace'],rows,strict=True),1):
        before = state()
        lead = before[0]
        second = min((z for z in bank if z!=lead),key=lambda z:bank[z].age)
        assert entry==[[lead,second],*before[1:]]
        events.append(prev.audit.score(before,r,j))
        y = r[j+24]
        majority += 2*y-1
        for k in (lead,second):
            x,h = check.PAIRS[k]
            bank[k].update(2*r[x]+r[h],y)
        if i%128:
            continue
        snapshot = log['blocks'][i//128-1]
        top = state()
        states.append(top)
        c = bank[top[0]]
        assert snapshot['state']==top and snapshot['seen']==c.age
        assert snapshot['digest']==digest(bank)
        if lower:
            complete = all(c.margin) and sum(map(abs,c.margin))==c.age
            allowed = tuple(int(u>0) for u in c.margin) in prev.audit.RULES
            ready = complete and allowed and c.age>=32
            assert snapshot['ready']==ready
            cost['readiness'] += 1
        else:
            assert snapshot['ready'] is None
        revision = snapshot['revision']
        if i==len(rows):
            assert revision is None
            continue
        scores = prev.ranking(rows[:i],j)
        assert scores==revision['scores']
        assert (revision['decision'] is None)==(i==128)
        keep = prev.relist(bank,scores['Adjusted'],'Support',revision['decision'])
        assert keep==revision['links']
        ids = check.bank_ids(keep)
        cost.update(sorts=1,support=int(i>128),created=len(set(ids)-bank.keys()))
        bank = {k:bank[k] if k in bank else prev.Ballot() for k in ids}
        assert len(bank)==6 and digest(bank)==revision['digest']
    return events,states,cost


def judge(stats):
    s = stats['swaps']
    q = stats['blocks'][-1]
    return (sum(q['bottom'])>=7 and q['paths'].count(False)<=2 and sum(q['upper'])<=614 and
            stats['late']['n']==4096 and stats['late']['errors']<=819 and
            s['conflicts']>=1800 and s['joint']>=s['conflicts']-s['conflicts']//5 and s['noise_flips']<=409)


def verify(seed,item,donor,result):
    inputs,samples = regenerate(seed,item)
    mapping = item['mapping']
    locations = [mapping.index(i) for i in range(24)]
    def upper(row,sent):
        _,target,noise = row
        return [(sent+noise)[k] for k in locations]+target
    def match(order,j,width,leader):
        return (leader[1]=='0110' and
                set(check.PAIRS[leader[0]])=={order[j],order[(j+width)%8]})
    assert set(item['records'])==set(result['stats'])==set(ARMS)
    late = {}
    counts = Counter()
    for arm in ARMS:
        end = 1024 if arm=='Concurrent' else 2048
        stats,rec = result['stats'][arm],item['records'][arm]
        logs = rec['logs']
        assert len(rec['stops'])==8 and len(logs)==16 and len(rec['messages'])==end
        cost = Counter(dict(peak=96 if arm=='Concurrent' else 48,created=0,bottom=0,upper=0,
               feedback=16384,calls=32768,frozen=0,senders=393216,sorts=0,support=0,readiness=0))
        clocks = [end]*8
        if arm=='Yoked':
            assert rec['stops']==donor
        low_states,upper_states,bottoms,tops = [],[],[],[]
        for j,log in enumerate(logs[:8]):
            assert log['start']==0
            stop = rec['stops'][j]
            if arm=='Ready':
                first = next((t*128 for t,d in enumerate(log['blocks'],1) if d['ready']),None)
                assert first==stop
            elif arm!='Yoked':
                assert stop==(1024 if arm=='Staged' else None)
            lo = stop or end
            if arm=='Concurrent':
                clocks[j] = 0
            else:
                clocks[item['assignment'][j]] = lo
            events,history,used = replay(log,[u[0] for u in inputs[:lo]],item['initial'][j],j,True)
            cost.update(used)
            cost.update(bottom=lo,frozen=end-lo)
            low_states.append(history)
            bottoms.extend(events)
        predicted = []
        for i,row in enumerate(inputs[:end]):
            active = []
            for j,log in enumerate(logs[:8]):
                if i<len(log['trace']):
                    ids,*terms = log['trace'][i]
                    active.append([ids[0],*terms])
                else:
                    active.append(low_states[j][-1])
            z = forecasts(active,row[0])
            assert list(map(int,rec['messages'][i]))==z
            predicted.append(upper(row,z))
        bad,paid,wrong = [0]*8,[0]*8,[0]*8
        for j,log in enumerate(logs[8:]):
            offset = clocks[j]
            assert log['start']==(offset if offset<end else None)
            data = predicted[offset:]
            events,history,used = replay(log,data,item['upper'][j],j,False)
            cost.update(used)
            cost.update(upper=len(data))
            upper_states.append(history)
            tops.append(events)
            p,q = sorted([mapping[j],mapping[(j+2)%8]])
            k = check.PAIRS.index((p,q))
            for row,entry in zip(data,log['trace'],strict=True):
                mismatch = row[p]^row[q]^row[24+j]
                bad[j] += mismatch
                if k in entry[0]:
                    paid[j] += 1
                    wrong[j] += mismatch
        assert stats['disagreements']==bad and stats['paid']==paid and stats['wrong']==wrong
        assert cost['upper']+cost['bottom']==16384
        assert rec['costs']==dict(cost)
        late[arm] = [h[-512:] for h in tops]
        prev.audit.check_totals(stats['lower'],bottoms)
        prev.audit.check_totals(stats['upper'],[v for h in tops for v in h])
        prev.audit.check_totals(stats['late'],[v for h in late[arm] for v in h])
        assert len(stats['blocks'])==end//128
        milestones = []
        for b,block in enumerate(stats['blocks'],1):
            low = [h[min(b,len(h)-1)] for h in low_states]
            high = [h[max(0,b-clocks[j]//128)] for j,h in enumerate(upper_states)]
            a = [match(item['layout'],j,1,low[j]) for j in N]
            c = [match(mapping,j,2,high[j]) for j in N]
            paths = [a[j] and a[(j+2)%8] and c[j] for j in N]
            mistakes = [0]*8
            errors = [0]*8
            recipient = []
            for obs in samples['recipient']:
                bits = forecasts(low,obs[0])
                r = upper(obs,bits)
                recipient.append(r)
                guesses = forecasts(high,r)
                for j in N:
                    mistakes[j] += bits[j]^obs[0][24+j]
                    errors[j] += guesses[j]^obs[1][j]
            assert block==dict(t=b*128,lower=mistakes,upper=errors,bottom=a,top=c,paths=paths)
            milestones.append(sum(paths))
        for n,k in ((6,'six'),(8,'eight')):
            assert stats[k]==next(((i+1)*128 for i in range(len(milestones)) if min(milestones[i:])>=n),2176)
        assert stats['incorrect']==[bool(rec['stops'][j] and not a[j]) for j in N]
        donor_signals = [upper(obs,forecasts(low,obs[0])) for obs in samples['donor']]
        tally = Counter()
        for z,row in enumerate(rec['swaps']['normal']):
            for j in N:
                u,v = recipient[z][24+j],donor_signals[z][24+j]
                g,h,i = [int(rec['swaps'][k][z][j]) for k in ('normal','swap','noise')]
                tally.update(conflicts=int(u!=v),joint=int(u!=v and (g,h)==(u,v)),
                    original=int(u!=v and g==u),donor=int(u!=v and h==v),flips=int(u!=v and g!=h),
                    same_flips=int(u==v and g!=h),all_donor=int(h==v),noise_flips=int(i!=g))
        assert stats['swaps']==dict(tally)
        for k in ('normal','swap','noise'):
            assert len(rec['swaps'][k])==512
        for i,(x,y) in enumerate(zip(recipient,donor_signals,strict=True)):
            left,right = x[:24],y[:24]
            for pos in mapping[:8]:
                left[pos],right[pos] = right[pos],left[pos]
            for k,r in [('normal',x),('swap',left),('noise',right)]:
                assert forecasts(high,r)==list(map(int,rec['swaps'][k][i]))
        assert stats['pass']==judge(stats)
        counts.update(calls=32768,live=16384,frozen=len(milestones)*8192,swaps=12288,
                      frozen_reads=cost['frozen'])
    for method in ('Staged','Yoked'):
        for which in ('late','strict'):
            errors = Counter()
            for j in N:
                for g,o in zip(reversed(late['Ready'][j]),reversed(late[method][j])):
                    if which=='late' or g[1]+o[1]==0:
                        errors[g[0],o[0]] += 1
            assert result['comparisons'][method][which]==dict(n=errors.total(),saved=errors[0,1],lost=errors[1,0],
                 reference=errors[1,1]+errors[0,1],errors=errors[1,1]+errors[1,0])
    return counts


def decision(results,items):
    blocks = {}
    for label,seeds in BLOCKS:
        groups = {}
        for k in ARMS:
            rows = [results[s]['stats'][k] for s in seeds]
            logs = [items[s]['records'][k] for s in seeds]
            dates = sorted(q['six'] for q in rows)
            groups[k] = dict(late=sum(q['late']['errors'] for q in rows),six=(dates[1]+dates[2])/2,
                test=sum(sum(q['blocks'][-1]['upper']) for q in rows),
                low=sum(sum(q['blocks'][-1]['lower']) for q in rows),false=sum(sum(q['incorrect']) for q in rows),
                passed=all(judge(q) for q in rows),
                updates=sum(len(o['trace']) for rec in logs for o in rec['logs'][:8]),
                reads=sum(r['costs']['frozen'] for r in logs))
        close = True
        for seed in seeds:
            a,b = (results[seed]['stats'][k] for k in ('Ready','Staged'))
            close &= max(a['late']['errors']-b['late']['errors'],
                        sum(a['blocks'][-1]['upper'])-sum(b['blocks'][-1]['upper']))<=409
        r,y,s,c = (groups[k] for k in ARMS)
        assert r['updates']==y['updates'] and r['reads']==y['reads']
        good = all([close,r['passed'],s['passed'],r['false']==0,r['low']<=s['low'],r['updates']<s['updates'],
                    r['six']<=s['six']-128,r['late']<c['late'],r['test']<c['test']])
        timing = y['test']>r['test'] and y['false']>r['false']
        blocks[label] = dict(groups=groups,close=close,good=good,timing=timing)
    return dict(blocks=blocks,recommend=all(t['good'] for t in blocks.values()),
                timing=all(t['timing'] for t in blocks.values()))


def anchors(folder,scores,items):
    for stem,pin in PINS.items():
        blob = (folder/(stem+'.json')).read_bytes()
        assert sha256(blob).hexdigest()==pin
        past = json.loads(blob)
        for seed in BLOCKS[0][1]:
            for name in ('Staged','Concurrent'):
                arm = name if name=='Staged' else 'Concurrent1024'
                if stem=='summary':
                    old = past[seed]['endpoints'][arm]
                    now = scores[seed]['stats'][name]
                    assert old['late']==now['late'] and old['paths']==now['blocks'][-1]['paths']
                    assert old['swaps']==now['swaps'] and old['final']['errors']==sum(now['blocks'][-1]['upper'])
                else:
                    p,r = past[seed],items[seed]
                    assert all(p[k]==r[k] for k in ('mapping','initial','upper','layout','lower','sources','extras'))
                    run = r['records'][name]
                    assert p['swaps'][arm]==run['swaps']
                    for j,log in enumerate(run['logs']):
                        key = (('Bottom','Learned') if name=='Staged' else ('Lower','Concurrent'))[j//8]
                        ref = p['records'][key]
                        assert log['trace']==ref['trace'][j%8][:1024]
                        for n,block in enumerate(log['blocks'],1):
                            prior = ref['stages'].get(str(128*n))
                            state = ref['end'] if prior is None else prior['before']
                            assert state['digests'][j%8]==block['digest']
                            if n<8:
                                assert prior['scores'][j%8]==block['revision']['scores']
                                assert prior['links'][j%8]==block['revision']['links']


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
        data = (args.out/name).read_bytes()
        assert sha256(data).hexdigest()==digest and name not in files
        files[name] = json.loads(data) if name.endswith('.json') else data.decode()
    assert set(files)=={'summary.json','evidence.json','resources.json','comparison.html'}
    report,items,costs = (files[k+'.json'] for k in ('summary','evidence','resources'))
    scores = report['cases']
    viewer = json.JSONDecoder().raw_decode(files['comparison.html'].split('const DATA=',1)[1])[0]
    assert set(scores)==set(items)==set(costs)==set(viewer)=={n for _,seeds in BLOCKS for n in seeds}
    anchors(args.base,scores,items)
    total = Counter()
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = []
        for _,seeds in BLOCKS:
            for i,k in enumerate(seeds):
                donor = items[seeds[(i+1)%4]]['records']['Ready']['stops']
                futures.append(pool.submit(verify,k,items[k],donor,scores[k]))
                assert set(costs[k])==set(ARMS) and all(0<d<float('inf') for d in costs[k].values())
                assert viewer[k]==dict(assignment=items[k]['assignment'],summary=scores[k]['stats'],
                               stops={arm:r['stops'] for arm,r in items[k]['records'].items()})
        for f in futures:
            total.update(f.result())
    assert decision(scores,items)==report['decision']
    print('Verified C79 controls, timing, assignments, messages, histories, gates and viewer',dict(total))


if __name__=='__main__':
    main()

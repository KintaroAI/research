"""C112 self-review. Refit each learner directly from retained row indices and paid observations."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np

import check_recombine_detectors as audit

HASHES = dict(summary='b6eb14d66296eb6e13bb53512d91e83a52c7ccb3b7f145c7f03b42ee8e95b305',
              evidence='7ed00a30bcbe3f0ca0af094ec4ccfcefe57768957e9e5fda68f1893aa740a7d7')
GROUPS = dict(**audit.GROUPS,fresh=list(range(11101,11197)))
ARMS = ['FixedRecent','FixedFirst','EmptyRecent','EmptyFirst','AdaptiveRecent','AdaptiveFirst']
FIELDS = ['chosen','ties','errors','novel','whole','live','asked','guesses','reports']
COUNTS = ['exact','errors','novel','live','gains','lost','extra','ties']


def check_task(job):
    seed,layout,c,record,g,u,data,evidence = job
    when = u['switch']
    prior_path = u['Search']['actions'][:when]
    key = '-'.join([seed,*map(str,c['pair'])])
    ranks = [Random(f'offer-{key}-{i}').sample(range(32),32) for i in range(when,4)]
    ordered = np.array(Random('Scratch-'+key).sample(range(3584),3584))
    a,b = c['pair']
    ring = [v[0] for v in layout['pairs']]
    raw = record['raw']
    assert len(raw)==len(set(raw))==256
    assert [int(''.join(x[i] for i in ring),2) for x in raw]==c['order']
    values = np.array([[int(x[i]+x[j],2) for x in raw] for i,j in layout['pairs']],dtype=np.uint8)
    matrix = audit.matrices('Scratch',c,values,None,None,None,layout)[0]
    golden = np.array([int(audit.GATES[g][int(layout['hidden'][a][x]+layout['hidden'][b][y],2)])
                       for x,y in zip(values[a],values[b],strict=True)])
    quartet = np.array([int(''.join(x[j] for j in c['quartet']),2) for x in raw])
    strict = np.bincount(quartet[:64],minlength=16)[quartet]==0
    assert data['novel']==strict.sum()
    assert (seed,c['pair'],g,when)==(data['seed'],data['pair'],data['gate'],data['switch'])
    assert [u['results'][k] for k in ['Stay','Request','Fresh']]==[data[k] for k in ['stay','full','empty']]
    prefix = record['prefix']['Search']
    paid = list(range(32))+[a[0]+32 for a in prior_path]
    old_live = prefix['reports'][g].count('0')+sum(q[4]==0 for q in prior_path)
    assert evidence==dict(indices=paid,answers=''.join(map(str,golden[paid])),priority=audit.digest(ordered.tolist()),
                          rankings=ranks,before=old_live)
    assert prefix['reports'][g]==''.join(str(int(int(p)==y)) for p,y in zip(prefix['guesses'][g],golden[:32],strict=True))
    assert all(v[-1]==int(v[-2]==golden[32+v[0]]) for v in prior_path)
    controls = {k:[z[0] for z in path['actions']] for k,path in
                [('Fixed',u['bought'][str(when)]),('Empty',u['fresh'])]}
    assert set(data['curves'])==set(ARMS)
    for name in ARMS:
        kind = name.removesuffix('Recent').removesuffix('First')
        assert len(data['curves'][name])==37
        for n,x in enumerate(data['curves'][name]):
            take = min(n,len(paid))
            history = paid[len(paid)-take:] if name.endswith('Recent') else paid[:take]
            valid = np.array(ordered,copy=True)
            for j in history:
                valid = valid[matrix[j,valid]==golden[j]]
            seen = set(paid)
            choices = []
            guesses,feedback = '', ''
            for j,rank in enumerate(ranks):
                if kind=='Adaptive':
                    ones = matrix[32:64,valid].sum(axis=1).tolist()
                    row = max((i for i in rank if i+32 not in seen),key=lambda i:min(ones[i],len(valid)-ones[i]))
                else:
                    row = controls[kind][j]
                assert row+32 not in seen
                seen.add(row+32)
                choices.append(row)
                pred = matrix[row+32,valid[0]]
                guesses += str(pred)
                feedback += str(int(pred==golden[row+32]))
                valid = valid[matrix[row+32,valid]==golden[row+32]]
            assert len(valid)
            wrong = matrix[:,valid[0]]!=golden
            result = [int(valid[0]),len(valid),int(wrong[64:].sum()),int(wrong[strict].sum()),
                      int(wrong.sum()),old_live+feedback.count('0'),choices,guesses,feedback]
            assert result==x,(seed,c['pair'],g,name,n)
            if (n==0 and kind!='Fixed') or (n>=len(paid) and kind!='Empty'):
                base = data['empty' if not n else 'full']
                assert x[:6]==[base[0],*base[2:7]]
    return seed


def read_jobs(source,records,summary,logs):
    jobs = []
    for group,keys in GROUPS.items():
        counts = Counter()
        end = Counter()
        for seed in map(str,keys):
            row = source['layouts'][seed]
            assert row['before']==row['after']
            for c,log in zip(row['cases'],records[seed]['cases'],strict=True):
                for g,r in enumerate(c['trials']):
                    t = next((j for j,state in enumerate(r['Search']['states']) if state[2]),5)
                    assert t==r['switch']
                    end[str(min(36,32+t))]+=1
                    if t<5:
                        i = len(jobs)
                        assert not r['possible']
                        jobs.append((seed,row,c,log,g,r,summary['tasks'][i],logs[i]))
                    else:
                        stay = r['results']['Stay']
                        assert stay==r['results']['Request']==r['results']['Fresh']
                        counts.update(tasks=1,exact=int(stay[5]==0),errors=stay[3],novel=stay[4],unseen=c['novel'],
                                      live=stay[6],silent=int(not r['possible']))
        z = summary['groups'][group]
        assert dict(end)==z['lengths'] and dict(counts)==z['unchanged']
        assert z['n']+counts['tasks']==len(keys)*96
        for k,v in enumerate(z['costs']):
            sent = sum(min(k,x['switch']+32) for x in summary['tasks'] if int(x['seed']) in keys)
            first = sum(min(k,int(w))*q for w,q in end.items())
            recent = sum(int(w)*q for w,q in end.items()) if k else 0
            assert v==[sent,first,recent]
    assert len(jobs)==len(logs)==len(summary['tasks'])==228
    return jobs


def profile(rows):
    answer = dict(n=len(rows),unseen=sum(q['novel'] for q in rows),refs={},curves={})
    for m in ('stay','empty','full'):
        vals = [r[m] for r in rows]
        answer['refs'][m] = dict(exact=sum(not v[5] for v in vals),errors=sum(v[3] for v in vals),
                                 live=sum(v[6] for v in vals),novel=sum(v[4] for v in vals))
    for arm in ARMS:
        curve = []
        for i in range(37):
            z = [(q['curves'][arm][i],q['full'][5],q['stay'][5]) for q in rows]
            curve.append([sum(not v[4] for v,h,w in z),sum(v[2] for v,h,w in z),
                          sum(v[3] for v,h,w in z),sum(v[5] for v,h,w in z),
                          sum(not v[4] and w>0 for v,h,w in z),sum(v[4]>0 and not h for v,h,w in z),
                          sum(not v[4] and h>0 for v,h,w in z),sum(v[1]>1 for v,h,w in z)])
        answer['curves'][arm] = curve
    return answer


def limits(groups):
    bounds = {}
    for arm in ARMS:
        passed,strict = [],[]
        for i in range(37):
            ok=full=True
            for group in groups:
                target,start = group['refs']['full'],group['refs']['stay']
                e,m,_,_,_,miss,*_ = group['curves'][arm][i]
                ok &= 10*e>=9*target['exact']+start['exact'] and 10*m<=start['errors']+9*target['errors']
                full &= miss==0 and m<=target['errors']
            passed.append(ok)
            strict.append(full)
        bounds[arm] = [next((i for i in range(37) if all(s[i:])),None) for s in [passed,strict]]
    return bounds


def verify_aggregates(s):
    assert s['arms']==ARMS and s['fields']==FIELDS and s['counts']==COUNTS
    tasks = s['tasks']
    layouts = {q['seed'] for q in tasks}
    assert set(s['by_layout'])==set(s['deleted'])==layouts
    batches = {k:[q for q in tasks if int(q['seed']) in keys] for k,keys in GROUPS.items()}
    for key,b in batches.items():
        status = profile(b)
        assert all(s['groups'][key][k]==v for k,v in status.items())
        assert s['groups'][key]['limits']==limits([status])
    for seed in layouts:
        assert profile([q for q in tasks if q['seed']==seed])==s['by_layout'][seed]
        panels = [profile([q for q in b if q['seed']!=seed]) for b in batches.values()]
        assert limits(panels)==s['deleted'][seed]
    cap = limits(list(s['groups'].values()))
    assert cap==s['limits']
    main = ['Fixed','Adaptive']
    def bound(m):
        v = cap[m][0]
        return v if v is not None else 37
    votes = [k for k,rival in [('First','Recent'),('Recent','First')] if all(bound(m+k)<bound(m+rival) for m in main)]
    assert s['verdict']==(votes[0] if votes else 'Neither')


def main():
    if not __debug__:
        raise RuntimeError('Use assertions')
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('base','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    cli.add_argument('--jobs',type=int,default=2)
    p = cli.parse_args()
    assert 1<=p.jobs<=2
    old = {}
    for name,expected in HASHES.items():
        raw = (p.base/(name+'.json')).read_bytes()
        assert sha256(raw).hexdigest()==expected
        old[name] = json.loads(raw)
    names = ('summary.json','evidence.json','resources.json','comparison.html')
    parts = [(p.out/f).read_bytes() for f in names]
    assert (p.out/'SHA256SUMS').read_text()==''.join(sha256(x).hexdigest()+'  '+y+'\n' for x,y in zip(parts,names,strict=True))
    summary,logs,cpu = map(json.loads,parts[:3])
    template = Path(__file__).with_name('recent_history.html.in').read_text()
    assert template.count('@SUMMARY@')==1
    assert parts[3].decode()==template.replace('@SUMMARY@',parts[0].decode().rstrip('\n'))+'\n'
    assert len(cpu)==228 and all(q['prepare']>0 and q['fit']>0 for q in cpu)
    assert summary['prior']==audit.digest(old['summary']['layouts'])
    jobs = read_jobs(old['summary'],old['evidence'],summary,logs)
    verify_aggregates(summary)
    with ProcessPoolExecutor(p.jobs) as pool:
        for i,_ in enumerate(pool.map(check_task,jobs),1):
            if i%38==0:
                print('Verified',i,'requests and',i*6*37,'fits')
    print('Verified trigger, retained rows, controls, all histories, scores, thresholds, costs and viewer')


if __name__=='__main__':
    main()

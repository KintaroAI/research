"""Independent F219 letter extraction, archived scoring, work and verdict."""
from pathlib import Path
import math
import sys

import numpy as np

from audit216 import check_names, close, digest, load, win


OFFSETS = dict(Ask4=0,Stale4=-64,Late4=1,Last4=0,WideLast4=0)
TAGS = ('Dense','Base',*OFFSETS,'KeyDense')


def admitted(setup,spec):
    for obs,g in zip(setup['observations'],spec['input']+spec['control']+spec['measurement'],strict=True):
        assert obs['metric']==g['metric'] and obs['group']==g['group'] and obs['count']>=g['min_count']
        x,y = obs['value'],g['limit']
        assert math.isfinite(x) and {'==':x==y,'>=':x>=y,'<=':x<=y}[g['op']]


def replay(reader,rows,ids):
    """Fresh forward, read only true candidate bytes and normalize on CPU."""
    import torch
    output = np.zeros((len(rows),2,2,4),np.float64)
    traces = []
    for i in range(0,len(rows),2):
        x = ids[i:i+2].reshape(-1,ids.shape[-1]).long()
        y = reader(x)
        traces.append(reader.positions.cpu().numpy())
        take = []
        for j,r in enumerate(rows[i:i+2]):
            n = len(r['pair'][0])
            first = r['target']-1
            take.append(y[4*j:4*j+4,first:first+n])
        batch = torch.cat([z.view(4,-1,256).transpose(0,1) for z in take]).cpu().numpy().astype(float)
        batch -= np.logaddexp.reduce(batch,axis=2,keepdims=True)
        used = 0
        for j,r in enumerate(rows[i:i+2]):
            for side in (0,1):
                for candidate,name in enumerate(r['pair']):
                    for k,letter in enumerate(name.encode()):
                        output[i+j,side,candidate,k] = batch[used+k,2*side+candidate,letter]
            used+=len(r['pair'][0])
    return output,np.concatenate(traces)


def schedule(pos,rows,tag):
    assert tag in TAGS and pos.shape==(len(rows)*4,4 if tag in OFFSETS else 0)
    if tag in OFFSETS:
        for j,r in enumerate(rows):
            first = r['target']-1+OFFSETS[tag]
            assert 0<=first and first+4<=8192
            assert np.all(pos[4*j:4*j+4]==np.arange(first,first+4))


def accounting(rows):
    t = 8192
    zero = votes = 0
    for start in range(0,t,128):
        blank = 128 if start==0 else 0
        for width in (128,256,512,1024,2048,4096):
            if start<=width:
                blank+=2
        zero+=128*blank
        votes+=sum(12+128+i for i in range(1,129))
    result = dict(kv_fp32_bytes_all_layers=64*1024*1024,
                  Dense=dict(legal=sum(range(1,t+1)),allocated=t*t),
                  Key=dict(legal_with_zeros=votes,empty=zero,allocated=t*(128+128+12),
                           leaf_distances=t-256,merge_slots=64*5*2))
    for tag,off in OFFSETS.items():
        wide = tag=='WideLast4'
        result[tag] = dict(layers=1 if 'Last' in tag else 4,allocated=4*(643 if wide else 8192))
        for gap,sample in [('medium',rows[:128]),('far',rows[128:])]:
            count = 0
            for r in sample:
                for q in range(r['target']-1+off,r['target']+3+off):
                    left = max(0,q-639) if wide else 0
                    count+=q-left+1
                    if wide and gap=='medium':
                        assert left<=r['first']
                    if wide and gap=='far':
                        assert left>=r['first']+len(r['pair'][0])
            result[tag][gap] = count/128
    return result


def paired(lp,rows,saved):
    hits = check_names(lp,rows,saved)
    for group,record in saved.items():
        costs = []
        for terms,r in zip(lp,rows,strict=True):
            a,b = r['pair']
            if group in ('all',a+'/'+b,'same' if a[0]==b[0] else 'different'):
                costs.append([-sum(terms[i,j,1:])/math.log(2) for i in (0,1) for j in (0,1)])
        x = np.mean(costs,axis=0)
        close(record['suffix_bits'],(x[0]+x[3])/2)
        close(record['wrong_suffix_bits'],(x[1]+x[2])/2)
        close(record['suffix_bits']+record['initial_bits'],record['correct_bits'])
    return hits


def decision(hits,saved):
    draws = np.random.default_rng(219).integers(128,size=(5000,128))
    ask = hits['Ask4']
    dense = hits['Dense']
    assert sum(dense)>=80
    assert saved['ask']==sum(ask) and saved['dense']==sum(dense)
    assert saved['dense_recovered']==sum(ask&dense)
    close(saved['fraction'],sum(ask)/sum(dense))
    ok = 5*sum(ask)>=4*sum(dense)
    for tag,x in hits.items():
        if tag=='Ask4':
            continue
        rec = saved[tag]
        change = ask-x
        ci = np.quantile(np.take(change,draws).sum(1)/128,[.025,.975])
        close(rec['gain'],sum(change)/128)
        close(rec['ci'],ci)
        assert rec['added']==sum(change==1) and rec['lost']==sum(change==-1)
        if tag in ('Base','Stale4'):
            ok = ok and ci[0]>0
    assert saved['passed']==ok
    return bool(ok)


def main(out,prior,recall,root):
    if not __debug__:
        raise RuntimeError('checks required')
    setup = load(out/'setup.json')
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    here = Path(__file__).resolve().parent
    task = here.parent/'tasks/00207-native-retry.json'
    assert setup['spec_sha256']==digest(task)
    assert load(task)['plan_sha256']==digest(task.with_suffix('.md'))
    admitted(setup,load(task))
    assert all(digest(here/(k+'.py'))==v for k,v in setup['code'].items())
    assert digest(prior/'setup.json')==setup['selection'] and digest(prior/'verified.json')==setup['prior']
    assert digest(recall/'verified.json')==setup['recall'] and digest(root/'setup.json')==setup['training']
    rows = load(prior/'setup.json')['rows'][256:512]
    assert result['work']==accounting(rows)
    verdicts = []
    for seed in ('1461','1462'):
        hits = {}
        assert set(result['results'][seed])==set(TAGS)
        for a in TAGS:
            path = out/f'{seed}-{a}.npz'
            rec = result['results'][seed][a]
            assert digest(path)==rec['sha']
            with np.load(path) as stored:
                lp = stored['letters']
                schedule(stored['positions'],rows,a)
            hits[a] = paired(lp[:128],rows[:128],rec['medium'])
            far = paired(lp[128:],rows[128:],rec['far'])
            if a in ('Dense','Base'):
                name = ('Dense' if a=='Dense' else 'Key')+'-'+seed
                sha = setup['checkpoints'][name]
                for ext,key in [('-resume.pt','weights'),('.json','fit'),('-scores.json','scores'),
                                ('-verified.json','verification')]:
                    assert digest(root/(name+ext))==sha[key]
                ref = np.array(load(root/(name+'-scores.json'))['intact']['scores'])
                err = abs(lp[:128].sum(-1)/math.log(2)-ref)
                diff = sum(hits[a]!=[win(z) for z in ref])
                drift = setup['archive'][name]
                close([err.mean(),err.max(),diff,sum(hits[a])],
                      [drift['mean'],drift['maximum'],drift['flips'],drift['both']])
                if seed=='1461':
                    assert diff==0 and err.max()<=1e-5
                else:
                    assert diff<=2 and err.mean()<=.005
            print(seed,a,'medium',int(hits[a].sum()),'far',int(far.sum()),
                  'different initials',rec['medium']['different'],flush=True)
        verdicts.append(decision(hits,result['summary']['starts'][seed]))
    assert result['summary']['decision']==('success' if all(verdicts) else 'negative')
    print('Independent scoring, request timing, work and decision checks passed.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

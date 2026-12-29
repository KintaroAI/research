"""F216 independent CPU audit of event timing, cost, metrics and decision."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


DELAYS = {'Auto':0,'Delay1':1,'Delay64':64}
TAGS = ('Dense',)+tuple(b+a for b in ('Local','Search') for a in ('Base',*DELAYS))


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a,b,tol=1e-10):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0)


def online(data,delay):
    """One pass, with only a counter and an expiry. No suffix inspection."""
    n,t = data.shape
    out = np.full((n,6*math.ceil(math.log2(t))),-1,dtype=np.int64)
    for row,values in enumerate(data.tolist()):
        bursts,ready = 0,256
        for i,c in enumerate(values):
            if i<ready or not 65<=c<=90 or bursts>=2*math.ceil(math.log2(i+1)):
                continue
            for offset in range(3):
                p = i+delay+offset
                if p<t:
                    out[row,3*bursts+offset] = p
            bursts+=1
            ready=i+3
    return out


def sources(prior,cache,setup):
    spec = load(prior/'setup.json')
    assert digest(prior/'setup.json')==setup['selection']
    data = Path(__file__).resolve().parent/'data/tinystories/TinyStories_all_data/data01.json'
    assert digest(data)==spec['selection']['data01']
    corpus = load(data)
    rows = spec['rows'][256:512]
    ids = []
    for r in rows:
        doc = corpus[r['index']]['story'].strip().encode()
        i,j = r['first'],r['target']
        a,b = r['pair']
        assert len(a)==len(b) and i+len(a)+r['gap']==j
        for early in (a,b):
            for late in (a,b):
                s = doc[:i]+early.encode()+doc[i+len(a):j]+late.encode()
                ids.append(np.frombuffer(s.ljust(2048,b'\0'),np.uint8))
    stream = cache/'report.bin'
    assert digest(stream)==setup['report']
    ordinary = np.fromfile(stream,np.uint8)[256*8192:288*8192].reshape(32,8192)
    return rows,np.stack(ids),ordinary


def budget(t):
    full = t*(t+1)//2
    local = sum(i+1-max(0,i//128-1)*128 for i in range(t))
    rect = 128**2+(t-128)*256
    regular = dict(Dense=dict(legal=full,allocated=t*t),
                   Local=dict(legal=local,allocated=rect,visited=0,rank_slots=0))
    legal,allocated,visited,rank = local,0,0,0
    for tile in range(t//32):
        end = max(0,(tile//4-1)*128)
        width = t
        live = padded = 0
        allocated+=32*384
        while width>=32:
            probes = live*2+(end//width)%2
            slots = padded*2+1
            visited+=probes
            rank+=slots
            legal+=max(0,probes-4)*16*32
            allocated+=max(0,slots-4)*16*32
            live,padded = min(probes,4),min(slots,4)
            width//=2
        legal+=live*32*32
    regular['Search'] = dict(legal=legal,allocated=allocated,visited=visited,rank_slots=rank,
        key_distance_vectors=t*int(math.log2(t//64)),tree_mean_inputs=t+2*(t//32-1))
    n = int(math.log2(t))*2
    return dict(regular=regular,kv_fp32_bytes_all_layers=t*8192,t=t,
                gated=dict(bytes_tested=t,candidate_slots=t*n,max_starts=n,queries=3*n,allocated=3*n*t))


def accounting(trace,auto,t,rows=None):
    n = len(trace)
    accepted = sum((a[::3]>=0).sum().item() for a in auto)
    valid = [[int(q) for q in row if q>=0] for row in trace]
    reads = sum(map(len,valid))
    assert all(q==sorted(set(q)) for q in valid)
    result = dict(n=n,accepted=accepted,reads=reads,legal=sum(sum(q)+len(q) for q in valid),
                  allocated=t*trace.size,dropped=3*accepted-reads)
    if rows is not None:
        totals = np.zeros(8,dtype=int)
        for q,r in zip(valid,rows,strict=True):
            first = r['target']-1
            last = first+len(r['pair'][0])-1
            useful = [x for x in q if x<=last]
            totals += [len(useful),sum(useful)+len(useful),sum(x>last+1 for x in q),
                       last+1 in q,len(set(q)&set(range(first,last+1))),first in q,
                       first+1 in q[::3],set(range(first+1,last+1))<=set(q)]
        result.update(zip(('causal_reads','causal_pairs','padding','unscored_final','scored',
                           'initial','starts_at_target','suffix_complete'),totals.tolist(),strict=True))
    return result


def check_routes(path,work,rows,ids,ordinary):
    with np.load(path) as trace:
        for task,x in [('names',ids),('text',ordinary)]:
            t = x.shape[1]
            target = work[task]
            for k,v in budget(t).items():
                assert target[k]==v,(task,k,v,target[k])
            auto = online(x,0)
            for a,delay in DELAYS.items():
                slots = online(x,delay)
                np.testing.assert_array_equal(slots,trace[task+'_'+a])
                if task=='text':
                    assert accounting(slots,auto,t)==target[a]
                else:
                    for offset,gap in [(0,'medium'),(128,'far')]:
                        pos = slice(4*offset,4*(offset+128),4)
                        value = accounting(slots[pos],auto[pos],t,rows[offset:offset+128])
                        assert value==target[a][gap]
    starts = auto[:,::3]
    assert work['text']['starts_per_quarter']==np.histogram(starts,bins=[0,2048,4096,6144,8192])[0].tolist()
    assert work['text']['exhausted_rows']==sum(-1 not in row for row in starts)
    mask = np.full(ordinary.shape,-1)
    for i,line in enumerate(auto):
        for index,p in enumerate(line):
            if p>=0:
                mask[i,p]=index%3
    eligible = np.isin(ordinary,np.arange(65,91))
    eligible[:,:256] = False
    return dict(all=mask>=-1,automatic=mask!=-1,remaining=mask==-1,afterCapital=mask==0,
                afterOne=mask==1,afterTwo=mask==2,eligible=eligible,unselected=eligible&(mask!=0))


def check_ordinary(bits,masks,stats):
    assert set(stats)==set(masks)
    assert np.isfinite(bits).all() and (bits[:,:,0]>=0).all() and np.isin(bits[:,:,1],[0,1]).all()
    for key,sel in masks.items():
        record = stats[key]
        assert record['n']==int(sel.sum())
        if record['n']:
            close([record['bpb'],record['error']],[x[sel].astype('float64').mean() for x in bits.transpose(2,0,1)])
        else:
            assert record['bpb'] is None and record['error'] is None


def win(scores):
    margins = scores[:,0]-scores[:,1]
    return int(margins[0]>0>margins[1])


def check_names(letters,rows,saved):
    assert letters.shape==(128,2,2,4) and np.isfinite(letters).all() and letters.max()<=0
    groups,hits = {},[]
    for r,lp in zip(rows,letters,strict=True):
        a,b = r['pair']
        n = len(a)
        assert not lp[:,:,n:].any()
        if a[0]==b[0]:
            close(lp[:,0,0],lp[:,1,0],1e-6)
        first = 0 if a[0]!=b[0] else 1
        assert a[first]!=b[first]
        x = sum(lp[:,:,i] for i in range(n))
        suffix = sum(lp[:,:,i]/math.log(2) for i in range(1,n))
        vals = [win(x),win(lp[:,:,0]),win(suffix),win(lp[:,:,first]),
                (x.trace()-x[:,::-1].trace())/(2*math.log(2)),
                -x.trace()/(2*math.log(2)),-x[:,::-1].trace()/(2*math.log(2)),
                -lp[:,:,0].trace()/(2*math.log(2))]
        hits.append(vals[0])
        for k in ('all','different' if not first else 'same',a+'/'+b):
            groups.setdefault(k,[]).append(vals)
    assert set(groups)==set(saved)
    for k,y in groups.items():
        rec = saved[k]
        assert rec['n']==len(y)
        close([rec[a] for a in ('both','initial','suffix','distinguishing')],np.sum(y,axis=0)[:4])
        close(rec['median'],np.median(np.array(y)[:,4]))
        close([rec[a] for a in ('correct_bits','wrong_bits','initial_bits')],np.mean(y,axis=0)[5:])
    return np.array(hits)


def check_decision(hits,bpb,rows,earlier,saved):
    draws = np.random.default_rng(216).integers(128,size=(5000,128))
    subset = np.array([a[0]!=b[0] for a,b in (r['pair'] for r in rows[:128])])
    assert subset.sum()==43
    for base in ('Local','Search'):
        rec = saved[base]
        actual = hits[base+'Auto']
        late = np.array([win(np.asarray(x)) for x in earlier[base+'Late']['scores'][:128]])
        diff = bpb[base+'Auto']-bpb[base+'Base']
        close(rec['delta_bpb'],diff)
        assert (rec['late'],rec['late_different'],rec['matched_late'],rec['reached'],rec['different'])==(
            late.sum(),late[subset].sum(),(actual&late).sum(),actual.sum(),actual[subset].sum())
        ok = (diff<=.005 and 5*actual.sum()>=4*late.sum() and 4*actual[subset].sum()>=3*late[subset].sum())
        for tag in ('Base','Delay64','Delay1'):
            val = rec[tag]
            shift = actual-hits[base+tag]
            ci = np.quantile(np.take(shift,draws).sum(1)/128,[.025,.975])
            close(val['ci'],ci)
            close(val['gain'],sum(shift)/128)
            assert (val['added'],val['lost'],val['different'])==(
                int((shift==1).sum()),int((shift==-1).sum()),int(shift[subset].sum()))
            if tag!='Delay1':
                ok = ok and ci[0]>0 and shift[subset].sum()>0
        assert bool(ok)==rec['passed']
    return saved['Local']['passed']


def main(out,cache,prior,transfer,retry):
    if not __debug__:
        raise RuntimeError('checks required')
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    setup = load(out/'setup.json')
    assert digest(transfer/'verified.json')==setup['transfer']
    assert digest(retry/'verified.json')==setup['retry']
    previous = load(retry/'verified.json')['results']
    report = load(transfer/'verified.json')['seeds']
    assert digest(out/'routes.npz')==result['traces']
    rows,ids,ordinary = sources(prior,cache,setup)
    masks = check_routes(out/'routes.npz',result['work'],rows,ids,ordinary)
    count = 0
    for seed in ('1461','1462'):
        hits,bpb = {},{}
        records = result['results'][seed]
        assert set(records)==set(TAGS)
        for tag in TAGS:
            rec = records[tag]
            path = out/f'{seed}-{tag}.npz'
            assert digest(path)==rec['sha']
            with np.load(path) as f:
                lp,y = f['letters'],f['text']
            check_ordinary(y,masks,rec['text'])
            hits[tag] = check_names(lp[:128],rows[:128],rec['medium'])
            far = check_names(lp[128:],rows[128:],rec['far'])
            bpb[tag] = float(y[:,:,0].astype(float).mean())
            if tag in ('Dense','LocalBase','SearchBase'):
                prior_scores = np.asarray(previous[seed][tag]['scores'])
                close(lp.sum(-1)/math.log(2),prior_scores,.001)
                np.testing.assert_array_equal(np.r_[hits[tag],far],[win(row) for row in prior_scores])
            if tag in ('Dense','SearchBase'):
                arm = 'Full' if tag=='Dense' else 'Key'
                source = transfer/f'{seed}-{arm}.npy'
                assert digest(source)==report[seed]['arms'][arm]['sha']
                close(y[:,:,0],np.load(source)[:,:,0],.001)
            print(seed,tag,'medium',hits[tag].sum(),'different',rec['medium']['different'],
                  'far',far.sum(),'all',round(bpb[tag],6),'auto',rec['text']['automatic'],flush=True)
        count+=int(check_decision(hits,bpb,rows,previous[seed],result['summary']['starts'][seed]))
    assert result['summary']['decision']==('negative','inconclusive','success')[count]
    print('Independent schedule, accounting, scoring and decision audit passed.',result['summary']['decision'])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

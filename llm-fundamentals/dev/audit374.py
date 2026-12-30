"""F374. Reconstruct the open histories, storage lengths and functional outcomes on CPU."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00362-subword-usefulbits.json'
N = 2048
M = 512
T = N+2*M
READS = {'Hybrid':(64,824),'Three':(128,824),'Two':(64,1080),'Four':(128,1080),'RandomFour':(64,2104)}
OLD = {'Earlier':824,'Eight':8248}
WIDTH = {'Full':544,'Packed':470,'Tail':32}


def expected_huffman(freq,history):
    """Regenerate the code lengths and the exact canonical stream independently."""
    import heapq
    counts = [(max(1,count),i) for i,count in enumerate(freq)]
    heapq.heapify(counts)
    children = []
    while len(counts)>1:
        w,a = heapq.heappop(counts)
        z,b = heapq.heappop(counts)
        heapq.heappush(counts,(w+z,len(freq)+len(children)))
        children.append((a,b))
    lengths = [0]*(len(freq)+len(children))
    for i in reversed(range(len(children))):
        for child in children[i]:
            lengths[child] = 1+lengths[len(freq)+i]
    lengths = lengths[:len(freq)]
    data = bytearray(lengths)
    width = max(lengths)
    codes = [None]*len(freq)
    value = 0
    for i in np.argsort(lengths,kind='stable'):
        codes[i] = [(value>>(width-j-1))&1 for j in range(lengths[i])]
        value += 1<<(width-lengths[i])
    assert value==1<<width
    for row in history:
        payload = np.packbits([bit for k in row for bit in codes[k]]).tobytes()
        data.extend(len(payload).to_bytes(2,'little'))
        data.extend(payload)
    return bytes(data)


def literal(raw,n):
    assert raw.shape==(T,(n*14+7)//8)
    vals = []
    for row in raw:
        value = int.from_bytes(row.tobytes(),'little')
        assert value>>(n*14)==0
        vals.append([(value>>(14*i))&16383 for i in range(n)])
    return np.array(vals)


def check_setup(out,paths):
    s,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert digest(SPEC)==s['spec_sha256'] and '4090' in s['device']
    spec = load(SPEC)
    assert digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    for q,a in zip(spec['input']+spec['control']+spec['measurement'],s['observations'],strict=True):
        assert q['group']==a['group'] and q['metric']==a['metric']
        assert q['op']=='==' and q['limit']==a['value']==0 and a['count']>=q['min_count']
    for key,v in s['code'].items():
        assert digest(HERE/(key+'.py'))==v
    for key,folder in paths.items():
        p = load(folder/'verified.json')
        assert p==load(folder/'scores.json') and s[key]==digest(folder/'verified.json')
        assert digest(folder/'setup.json')==(p['training'] if key=='f258' else p)['setup']
    for k,name,arm in [('Earlier','f280','Hybrid'),('Eight','f314','Eight'),
                       ('RandomFour','f346','RandomFour'),('Three','f357','Three'),('Four','f357','Four'),
                       ('Hybrid','short','Hybrid'),('Two','short','Two')]:
        folder = paths[name]
        path = folder/(arm+'.pt')
        p = load(folder/'verified.json')
        record = p['updates' if k in OLD else 'training'][arm]
        assert digest(path)==record['weights'] and path.stat().st_size==s['weights'][k]
        if k not in OLD:
            assert record['reason']=='complete'
    f257 = paths['f257']
    src = load(f257/'verified.json')
    for split,v in src['splits'].items():
        assert digest(f257/(split+'.bin'))==v['sha']
    f293 = paths['f293']
    assert digest(f293/'examples.npz')==load(f293/'verified.json')['raw']['examples']
    with np.load(f293/'examples.npz') as z:
        a,b,cues = z['text'],z['context'],z['cues']
    raw = np.fromfile(f257/'report.bin',dtype='<u2',count=N*960)
    np.testing.assert_array_equal(raw.reshape(N,960)[:,:576],a)
    assert np.flatnonzero((b[:,0]!=b[:,1]).sum(1)!=1).size==0
    np.testing.assert_array_equal(cues,(b[:,0]!=b[:,1]).argmax(1))
    assert cues.min()>=74 and cues.max()<512
    x = np.vstack([a[:,:544],b.reshape(-1,544)])
    data = expected_huffman(src['splits']['train']['frequencies'],x)
    assert data==(out/'huffman.bin').read_bytes()
    assert len(data)==s['huffman']==r['huffman']
    assert set(r['rows'])==set(READS)|set(OLD)|set(WIDTH)
    assert set(r['raw'])=={'huffman.bin'}|{k+ext for k in r['rows'] for ext in ('.bin','.npz')}
    for k,sha in r['raw'].items():
        assert digest(out/k)==sha
    return s,r,x,a[:,544:],cues


def recount(output,key,x,y,cues,full):
    ids = output['ids']
    n = WIDTH.get(key,544)
    assert ids.dtype==np.uint16 and ids.shape==(T,n) and ids.max()<10000
    prob = output['names']
    assert prob.shape==(M,2,2) and np.isfinite(prob).all()
    assert np.all(np.exp2(prob).sum(2)<=1+1e-12)
    a,b,c,d = prob.reshape(M,4).T
    wins = (a>b)&(d>c)
    read = ids[N:].reshape(M,2,n)
    real = x[N:].reshape(M,2,544)
    copied = np.zeros(M,dtype=bool)
    for i,j in enumerate(cues):
        if j>=544-n:
            copied[i] = np.array_equal(read[i,:,j-544+n],real[i,:,j])
    cost,pred = output['cost'],output['pred']
    assert cost.shape==pred.shape==y.shape==(N,32)
    assert np.isfinite(cost).all() and np.all(cost>=0) and (cost[pred!=y]>=1-1e-10).all()
    assert pred.dtype==np.uint16 and pred.max()<10000
    if key not in WIDTH:
        span = READS.get(key,(64,0))[0]
        count = 0
        for i,(pair,cue) in enumerate(zip(read,cues,strict=True)):
            diff = np.flatnonzero(pair[0]!=pair[1])
            assert np.all(diff//span==cue//span)
            count += bool(np.any(diff!=cue))
        extra = dict(changes=count,text=(ids[:N,:512]==x[:N,:512]).mean(),
                     names=(ids[N:,:512]==x[N:,:512]).mean())
    else:
        extra = {}
    if full is None:
        assert key=='Full'
        full = wins
    g = dict(medium=wins[:128].sum(),far=wins[128:256].sum(),transfer=wins[256:].sum())
    stats = dict(wins=wins.sum(),retained=(wins&full).sum(),groups=g,cue=copied.sum(),wins_cue=(wins&copied).sum(),
                 bits=cost.mean(),first=cost[:,0].mean(),top=(pred==y).mean(),**extra)
    return stats,wins,cost.mean(1)


def compare(values,r):
    contrasts = [(k,'Full') for k in READS]+[('Hybrid','Packed'),('Three','Packed'),
                 ('Hybrid','Three'),('Two','Four'),('Hybrid','Earlier')]
    checks = {}
    assert len(r['pairs'])==len(contrasts)
    for a,b in contrasts:
        item = r['pairs'][a+'/'+b]
        for i,label in enumerate(('names','cost')):
            v = values[a][i].astype(float)-values[b][i]
            sample = np.random.default_rng(2931).choice(len(v),size=(5000,len(v)))
            actual = np.percentile(v[sample].mean(1),[2.5,97.5])
            np.testing.assert_allclose(actual,item[label]['ci95'],atol=1e-12,rtol=0)
            assert abs(item[label]['estimate']-v.mean())<=1e-12
        if b=='Full':
            checks[a] = item['names']['ci95'][0]>-.05 and item['cost']['ci95'][1]<.01
    assert checks==r['checks'] and r['decision']==('success' if checks['Hybrid'] else 'negative')


def audit(out,*folders):
    names = ['f257','f258','f263','f284','f289','f293','f280','f314','f323','f346','f357','short']
    paths = dict(zip(names,folders,strict=True))
    s,r,x,y,cues = check_setup(out,paths)
    f293,f323 = paths['f293'],paths['f323']
    values = {}
    for key in (*WIDTH,*OLD,*READS):
        with np.load(out/(key+'.npz')) as record:
            output = dict(record)
        raw = np.fromfile(out/(key+'.bin'),dtype='u1').reshape(T,-1)
        ids = output['ids']
        ref = None
        if key in WIDTH:
            np.testing.assert_array_equal(literal(raw,WIDTH[key]),ids)
            np.testing.assert_array_equal(ids,x[:,-WIDTH[key]:])
            ref = f293/('results-'+key+'.npz')
        else:
            np.testing.assert_array_equal(literal(raw[:,-56:],32),ids[:,-32:])
            np.testing.assert_array_equal(ids[:,-32:],x[:,-32:])
            if key in OLD:
                assert raw.shape[1]==OLD[key]
                folder,file = (f293,'Hybrid') if key=='Earlier' else (f323,'Eight')
                ref = folder/('results-HybridOpen.npz' if key=='Earlier' else 'results-EightAll.npz')
                with np.load(folder/(file+'.npz')) as z:
                    if key=='Earlier':
                        pred,packet = np.vstack([z['read'],z['restored']]),np.vstack([z['text'],z['names']])
                    else:
                        pred,packet = z['ids'],z['wire']
                    np.testing.assert_array_equal(pred.reshape(T,512),ids[:,:512])
                    np.testing.assert_array_equal(packet.reshape(T,-1),raw[:,:-56])
            else:
                assert raw.shape[1]==READS[key][1]
                origin,label = dict(Hybrid=('short','Hybrid-Hybrid'),Two=('short','Two-Two'),
                                    RandomFour=('f346','RandomFour'),Three=('f357','Three3'),
                                    Four=('f357','Four4'))[key]
                with np.load(paths[origin]/(label+'.npz')) as z:
                    expected = z['wire'].reshape(512,-1)[::5]
                    np.testing.assert_array_equal(raw[:1648:16,:expected.shape[1]],expected)
                    np.testing.assert_array_equal(ids[:1648:16,:256],z['pred'].reshape(512,-1)[::5])
        if ref is not None:
            assert digest(ref)==load(ref.parent/'verified.json')['raw'][ref.stem]
            with np.load(ref) as z:
                for k in ('pred','names','cost'):
                    np.testing.assert_array_equal(output[k],z[k][0] if key=='Eight' else z[k])
        previous = values['Full'][0] if values else None
        stats,wins,cost = recount(output,key,x,y,cues,previous)
        stats.update(bytes=raw.shape[1],model=s['weights'].get(key,0))
        assert stats==r['rows'][key]
        values[key] = wins,cost
    compare(values,r)
    print('F374 independent recount passed',r['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==14
    audit(*map(Path,sys.argv[1:]))

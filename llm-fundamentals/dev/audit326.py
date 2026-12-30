"""F326. NumPy audit of the training stream, frozen model, bit strings and outcomes."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00314-subword-lexicon.json'
RNG = np.random.default_rng(3101)
DRAWS = np.column_stack([RNG.choice(np.arange(i,48,2),size=(5000,24)) for i in (0,1)])
ROW = np.arange(768)
LABEL = ROW%8
OTHER = ROW^8
CANDIDATES = (OTHER//8*8)[:,None]+np.arange(8)
DIMS = (48,2,8)


def equal(a,b):
    np.testing.assert_array_equal(a,b)


def same(a,b,atol=1e-11):
    np.testing.assert_allclose(a,b,atol=atol,rtol=0,equal_nan=False)


def hash_array(x):
    return sha256(x.tobytes()).hexdigest()


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),(a.keys(),b.keys())
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,(str,bool)):
        assert a==b,(a,b)
    else:
        same(a,b)


def votes(scores):
    result = (scores.max(-1,keepdims=True)-scores)<=1e-9
    return result/result.sum(-1,keepdims=True)


def interval(raw):
    values = np.asarray(raw).reshape(48,-1).mean(1)
    return dict(estimate=float(values.mean()),episodes=values,
                ci95=np.percentile(values[DRAWS].mean(1),[2.5,97.5]))


def diff(a,b):
    return interval(np.array(a['episodes'])-np.array(b['episodes']))


def sources(out,paths):
    s = load(out/'verified.json')
    assert s == load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    cfg = load(out/'setup.json')
    assert cfg['spec_sha256']==digest(SPEC) and cfg['seed']==3261 and cfg['threads']==3
    spec = load(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for key,cell in zip(spec['input']+spec['control']+spec['measurement'],cfg['observations'],strict=True):
        assert key['group']==cell['group'] and key['metric']==cell['metric']=='errors'
        assert key['limit']==cell['value']==0 and cell['count']>=key['min_count']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    assert set(s['raw'])=={arm+suffix for arm in ('Initial','Adjacent','Rotated')
                           for suffix in ('','-weights','-updates') if arm+suffix!='Initial-updates'}
    for k,h in s['raw'].items():
        path = out/(k+'.npz')
        assert h==digest(path) and s['archive_bytes'][k]==path.stat().st_size
    prior = {}
    for n,path in paths.items():
        assert cfg['f'+str(n)]==digest(path/'verified.json')
        rec = prior[n] = load(path/'verified.json')
        assert rec==load(path/'scores.json') and rec['setup']==digest(path/'setup.json')
    assert not any(z['hits'] for z in prior[313]['training'].values())
    train = np.memmap(paths[257]/'train.bin',mode='r',dtype='<u2')
    assert digest(paths[257]/'train.bin')==prior[257]['splits']['train']['sha']
    raw = np.random.default_rng(2991).choice(len(train)-79,size=327680,replace=False)
    starts = []
    for part in raw.reshape(-1,256):
        selected = train[part[:,None]+np.arange(80)]
        if all(len({v.tobytes() for v in block})==256 for block in (selected[:,:64],selected[:,64:])):
            starts.append(part)
        if len(starts)==1024:
            break
    starts = np.array(starts)
    with np.load(paths[299]/'offsets.npz') as archive:
        equal(starts,archive['starts'])
    rows = train[starts[:,:,None]+np.arange(80)]
    assert hash_array(starts)==cfg['offsets'] and hash_array(rows)==cfg['stream']
    assert not ((rows[:,1:,64:]==rows[:,:-1,64:]).all(2)).any()
    assert not ((rows[:,0,64:]==rows[:,-1,64:]).all(1)).any()
    df = np.zeros(10000,dtype='i8')
    for block in (rows[:,:,:64],rows[:,:,64:]):
        for group in block:
            seen = np.zeros((256,10000),dtype=bool)
            seen[np.arange(256)[:,None],group] = True
            df += seen.sum(0)
    idf = np.log(524289.0/(df+1))+1
    assert hash_array(idf)==cfg['idf']
    original = np.fromfile(paths[257]/'validation.bin',dtype='<u2')
    val = original[:96*1024].reshape(-1,96)[:,:80].copy()
    assert hash_array(val)==cfg['validation']
    panel = paths[313]/'panel.npz'
    assert digest(panel)==prior[313]['raw']
    with np.load(panel) as z:
        ids,pos,words,markers,neutral = (z[k] for k in ('ids','pos','word','markers','neutral'))
    assert ids.shape==(48,2,8,16) and np.unique(markers).size==32
    labels = markers[LABEL,words.ravel()]
    equal(ids.reshape(-1,16)[ROW,pos.ravel()],labels)
    assert (labels!=labels[OTHER]).all()
    for j,group in enumerate(markers):
        assert np.array_equal(np.unique(labels[LABEL==j]),np.sort(group))
        for first in (0,1):
            equal(np.bincount(words[first::2,:,j].ravel()),[12]*4)
    original = np.tile(ids.reshape(-1,16),(9,1,1))
    for j in range(1,9):
        original[j,ROW,pos.ravel()] = neutral if j==1 else labels[(ROW//8)*8+(LABEL-j+1)%8]
    assert hash_array(original)==cfg['edits']
    with np.load(paths[310]/'edits.npz') as z:
        equal(original,z['ids'].reshape(9,768,16))
    keep = np.array([[u not in set(ids[i//16,1-(i//8)%2].ravel()) for u in row]
                     for i,row in enumerate(original[0])])
    assert keep[ROW,pos.ravel()].all() and keep.sum(1).min()>=5
    equal(cfg['surviving'],[keep.sum(1).min(),keep.sum(),keep.sum(1).max()])
    with np.load(paths[310]/'Both.npz') as z:
        decoded = z['decoded'].reshape(768,16)
    exact = (decoded==original[0]).all(1)
    assert exact.mean()>=.90
    same(exact.mean(),prior[310]['views']['Both']['exact']['estimate'])
    refs = dict(Neural=prior[310]['views']['Adjacent'],Trigram=prior[310]['views']['Trigram'],
                Both=prior[310]['views']['Both'],Counts=prior[315]['views']['Counts'])
    for key in ('Fit48','Count48'):
        refs[key] = prior[312]['views']['Synopsis'][key]
    for key in ('intact','neutral'):
        for name,row in refs.items():
            for field in ('estimate','ci95','episodes'):
                same(row[key][field],s['references'][name][key][field])
        x = [set(r) for r in original[int(key=='neutral')]]
        raw = np.array([[len(x[i]&x[j]) for j in cand] for i,cand in enumerate(CANDIDATES)])
        compare(interval(votes(raw)[ROW,LABEL]),s['references']['Raw'][key])
    return s,idf.astype('f4'),original,keep,words.ravel(),pos.ravel(),decoded


def evolution(out,training):
    rng = np.random.default_rng(2831)
    target = np.hstack([rng.permutation(1024) for _ in range(8)])
    for arm in ('Adjacent','Rotated'):
        rec = training[arm]
        assert rec['steps']==8192 and 0<rec['seconds']<=2700
        with np.load(out/(arm+'-updates.npz')) as u:
            equal(u['order'],target)
            same(u['rates'],.00165+.00135*np.cos(np.arange(8192)*np.pi/8191))
            z = u['stats']
            assert z.shape==(8192,6) and np.isfinite(z).all() and z.min()>=0
            same(z[:,0],z[:,1]+.1*z[:,2],1e-6)
            assert z[:,3:5].max()<=1
            checks = u['validation']
        assert checks.shape==(6,4,256,256) and checks.max()<=16
        if arm=='Adjacent':
            start = checks[0]
        else:
            equal(checks[0],start)
        for step,matrix in zip((0,256,1024,2048,4096,8192),checks,strict=True):
            r = rec['history'][str(step)]
            on = matrix.diagonal(axis1=1,axis2=2)
            off = matrix[:,~np.eye(256,dtype=bool)]
            directions = [votes(side).diagonal(axis1=1,axis2=2).mean()
                          for side in (matrix,matrix.transpose(0,2,1))]
            same([r['matched'],r['other'],r['score']],[on.mean(),off.mean(),np.mean(directions)],1e-6)
            same(r['directions'],directions,1e-7)
            assert 16<=r['active']<=512 and 0<r['peak']<=1


def address_scores(out,name,ids,keep,idf,saved):
    """Re-embed in double precision, retaining exact FP32 ranking at the selection boundary."""
    with np.load(out/(name+'-weights.npz')) as params:
        equal(params['idf'],idf)
        table,proj = params['table'].astype(float),params['linear'].astype(float)
    assert table.shape==(10000,128) and proj.shape==(512,128)
    assert saved.shape==(10,768,512) and saved.dtype==np.float32
    for j,batch in enumerate([*ids,ids[0]]):
        w = idf[batch].astype(float)
        if j==9:
            w *= keep
        feature = (table[batch]*w[...,None]).sum(1) / w.sum(1,keepdims=True)
        z = (proj @ feature.T).T
        z -= z.mean(1,keepdims=True)
        z /= np.sqrt(np.mean(z**2,axis=1,keepdims=True))
        same(saved[j],z,2e-5)


def read_set(wire,k,scores):
    """Use Python integers for packets, sets for overlap and lexsort to break ties."""
    assert wire.shape==(10,*DIMS,k*9//8) and wire.dtype==np.uint8
    unroll = wire.reshape(10,768,-1)
    bits = np.empty((10,768,k),dtype='i4')
    for j in range(10):
        for i,b in enumerate(unroll[j]):
            n = int.from_bytes(b,'little')
            bits[j,i] = [(n>>(9*c))&511 for c in range(k)]
    assert (np.diff(bits,axis=2)>0).all()
    order = np.lexsort((np.broadcast_to(np.arange(512),scores.shape),-scores))
    equal(np.sort(order[:,:,:k],axis=2),bits)
    lookup = [[set(b) for b in group] for group in bits]
    def matrix(which,other):
        return [[len(lookup[which][i]&lookup[other][j]) for j in cand]
                for i,cand in enumerate(CANDIDATES)]
    return bits,np.array([matrix(j if j in (0,1,9) else 0,j) for j in range(10)])


def classify(bits,words):
    totals = np.zeros((2,768))
    selectors = []
    for support in combinations(range(4),2):
        labelled = (words==support[0])|(words==support[1])
        use = bits[0,labelled]
        excess = []
        for group in range(8):
            inside = LABEL[labelled]==group
            a = np.bincount(use[inside].ravel(),minlength=512)
            b = np.bincount(use[~inside].ravel(),minlength=512)
            excess.append(int((7*a-b).argmax()))
        selectors.append(excess)
        for side in (0,1):
            for j in np.flatnonzero(~labelled):
                present = set(bits[side,j])
                wins = [n for n,c in enumerate(excess) if c in present] or range(8)
                totals[side,j] += (LABEL[j] in wins)/len(wins)/3
    return dict(intact=totals[0].mean(),neutral=totals[1].mean(),
                families=totals[0].reshape(96,8).mean(0),selectors=selectors),totals


def results(sim,ids,pos,decoded):
    vote = votes(sim)
    actual = vote[0,ROW,LABEL]
    rotated,fixed = [],[]
    # Physical destination j contains category j-offset modulo eight.
    offsets = np.array([0,2,3,4,5,6,7,8])
    for position in range(8):
        shift = (position-LABEL)%8
        selected = sim[offsets[shift],ROW,position]
        row = selected[:,None]
        const = sim[offsets[(position-np.arange(8))%8,None],ROW[None,:],position].T
        equal(row[:,0],const[ROW,LABEL])
        fixed.append(votes(const)[ROW,LABEL])
        if position:
            rotated.append(vote[1+position,ROW,(LABEL+position)%8])
    good = decoded==ids[0]
    exact = good.all(1)
    marker = good[ROW,pos]
    return dict(intact=interval(actual),neutral=interval(vote[1,ROW,LABEL]),
                fixed=interval(np.mean(fixed,0)),rotated=interval(np.mean(rotated,0)),
                separate=interval(vote[9,ROW,LABEL]),
                separate_ties=int((vote[9].max(1)<1).sum()),
                ties=int((vote[0].max(1)<1).sum()),
                confusion=vote[0].reshape(96,8,8).mean(0),
                families=actual.reshape(96,8).mean(0),
                directions=actual.reshape(48,2,8).mean((0,2)),
                marker=interval(marker),exact=interval(exact),token=interval(good),
                marker_return=interval(actual*marker[OTHER]),joint=interval(actual*exact[OTHER]),
                uniform=interval(exact/8),donor=interval(decoded[(ROW//8)*8+(LABEL-1)%8]==ids[0]))


def usage(first,values):
    counts = Counter(first.ravel())
    shares = np.array(list(counts.values()))/first.size
    records = Counter(map(tuple,first))
    target = values[ROW,LABEL]
    off = values[LABEL[:,None]!=np.arange(8)]
    return dict(used=len(counts),unique=len(records),peak=max(records.values())/768,
                common=max(counts.values())/768,entropy=-(shares*np.log2(shares)).sum(),
                shared_true=int((target>0).sum()),shared_other=int((off>0).sum()),
                true_mean=target.mean(),other_mean=off.mean(),no_overlap=int((values.max(-1)==0).sum()),
                bytes=first.shape[1]*9//8)


def verify_model(out,name,idf,ids,keep,words,pos,decoded,record):
    report = {}
    with np.load(out/(name+'.npz')) as z:
        scored = z['scores'].reshape(10,768,512)
        address_scores(out,name,ids,keep,idf,scored)
        values = scored.astype(float)
        values /= np.linalg.norm(values,axis=2,keepdims=True)
        sim = np.empty((10,768,8))
        for j,y in enumerate(values):
            q = values[j if j in (0,1,9) else 0]
            sim[j] = np.sum(q[:,None,:]*y[CANDIDATES],axis=2)
        same(z['cosine'].reshape(10,768,8),sim)
        report['cosine'] = results(sim,ids,pos,decoded)
        for k in (8,16,32):
            h = str(k)
            bits,matrix = read_set(z['wire'+h],k,scored)
            equal(z['intersection'+h].reshape(10,768,8),matrix)
            row = results(matrix,ids,pos,decoded)
            x,y = classify(bits,words)
            same(z['transfer'+h].reshape(2,768),y)
            row['transfer'] = x
            row['usage'] = usage(bits[0],matrix[0])
            report[h] = row
    compare(report,record)
    print('F326 recounted',name,report['16']['intact']['estimate'],flush=True)


def verdict(s):
    table = s['views']
    a = table['Adjacent']['16']
    hit = a['intact']
    rivals = {k:v['intact'] for k,v in s['references'].items()}
    rivals.update({k:table[k]['16']['intact'] for k in ('Initial','Rotated')})
    rivals.update({k:table['Adjacent'][k]['intact'] for k in ('8','32','cosine')})
    rivals['neutral'] = a['neutral']
    delta = {k:diff(hit,v) for k,v in rivals.items()}
    for k in ('Initial','Rotated'):
        delta[k+'_separate'] = diff(a['separate'],table[k]['16']['separate'])
    delta['joint'] = diff(a['joint'],a['uniform'])
    compare(delta,s['gaps'])
    tests = dict(chance=hit['ci95'][0]>.125,separated=a['separate']['ci95'][0]>.125,
                 sides=min(a['directions'])>.125,families=sum(i>.125 for i in a['families'])>=6,
                 active=a['usage']['used']>=128,spread=a['usage']['peak']<=.05)
    for k in ('neutral','Initial','Rotated','Trigram'):
        tests[k] = delta[k]['ci95'][0]>0
    assert s['evidence']==tests
    gates = dict(signal=all(tests.values()),rate=hit['estimate']>=.25,
                 literal=delta['Count48']['ci95'][0]>0,
                 margin=delta['Counts']['ci95'][0]>-.05,
                 recovered=a['joint']['estimate']>.20,uniform=delta['joint']['ci95'][0]>0)
    assert s['gates']==gates
    assert s['decision']==('success' if all(gates.values()) else 'negative')
    print('F326 independent CPU recount passed',s['decision'])


def main(out,*paths):
    report,idf,ids,keep,words,pos,decoded = sources(out,dict(zip((257,299,310,312,313,315),paths,strict=True)))
    evolution(out,report['training'])
    for arm in ('Initial','Adjacent','Rotated'):
        verify_model(out,arm,idf,ids,keep,words,pos,decoded,report['views'][arm])
    verdict(report)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    main(*map(Path,sys.argv[1:]))

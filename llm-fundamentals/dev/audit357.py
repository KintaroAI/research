"""Independent CPU recovery of F357 data, bit packing, scores, intervals and gates."""
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
from audit280 import pack_reference
from audit343 import recount

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00345-subword-bitdepth.json'


def reference(x,bits):
    """Independent nearest-center selection and integer assembly. Input coordinates are FP16."""
    assert x.shape[1:]==(2,256)
    if bits==16:
        return np.asarray(x,dtype='<f2').view('u1').reshape(-1,1024)
    bound = {3:2.125,4:2.75}[bits]/16
    n = (1<<bits)-1
    thresholds = np.arange(1-n,n,2)*bound/n
    symbols = np.searchsorted(thresholds,x,side='right').reshape(-1,64,8)
    values = (symbols.astype('<u4')<<np.arange(0,8*bits,bits,dtype='<u4')).sum(-1,dtype='<u4')
    return values.view('u1').reshape(-1,64,4)[:,:,:bits].copy().reshape(len(x),-1)


def inverse(packets,bits):
    values = np.unpackbits(packets,axis=1,bitorder='little').reshape(-1,2,256,bits)
    bins = values @ (1<<np.arange(bits))
    centered = (2*bins-((1<<bits)-1)).astype('f8')
    return centered/np.linalg.norm(centered,axis=2,keepdims=True)


def draws(src,steps=30000):
    indices = np.random.default_rng(3571).integers(len(src)-255,size=steps*8)
    tokens = np.random.default_rng(3573).integers(10000,size=(len(indices),32),dtype='<u2')
    order = np.random.default_rng(3572)
    p,q,where = sha256(),sha256(),sha256()
    changes = 0
    for i in range(0,len(indices),1024):
        starts = indices[i:i+1024]
        X = src[starts[:,None]+np.arange(256)]
        p.update(X)
        x = X.reshape(-1,64)
        columns = np.sort(order.random(x.shape).argsort(axis=1)[:,:8],axis=1).astype('u1')
        where.update(columns)
        v = tokens[i:i+len(starts)].reshape(-1,8)
        changes += (np.take_along_axis(x,columns,axis=1)!=v).sum()
        np.put_along_axis(x,columns,v,axis=1)
        q.update(X)
    rates = np.array([.00015*j/1000 if j<=1000 else
                      .000015+.0000675*(1+math.cos(math.pi*(j-1000)/(steps-1000)))
                      for j in range(1,steps+1)],dtype='f4')
    record = dict(starts=sha256(indices).hexdigest(),positions=where.hexdigest(),
                  values=sha256(tokens).hexdigest(),changed=int(changes),rates=sha256(rates).hexdigest(),
                  Plain=p.hexdigest(),Random=q.hexdigest())
    return record,rates


def check_fit(out,key,fit,rates,truth):
    assert digest(out/(key+'.pt'))==fit['weights']
    file = out/(key+'-steps.npz')
    assert digest(file)==fit['log']
    n = fit['steps']
    assert 0<n<=30000 and n%1000==0
    with np.load(file) as trace:
        log,clock = trace['loss'],trace['seconds']
        assert log.shape==(n,8) and np.isfinite(log).all() and log[:,1].min()>0
        np.testing.assert_allclose(log[:,0],log[:,2:7].mean(1)+.5*log[:,7],atol=1e-6,rtol=1e-6)
        np.testing.assert_array_equal(rates[:n],trace['rates'])
        assert clock.shape==(n//1000,) and np.all(np.diff(clock)>0)
        assert 0<clock[0]<=clock[-1]<=fit['seconds'] and np.all(clock[:-1]<1600)
        h = fit['history']
        assert set(h)=={str(k) for k in (0,500,2000,5000,10000,20000,30000,n) if k<=n}
        for i,v in h.items():
            y = trace[i]
            assert y.shape==truth.shape and y.max()<10000
            assert (truth==y).mean()==v['acc']
            assert (truth==np.concatenate(np.split(y,2)[::-1])).mean()==v['donor']
        if n>=10000 and fit['reason']!='budget':
            weak = all(h[k]['acc']<.50 for k in ('5000','10000')) or all(
                h[k]['acc']-h[k]['donor']<.25 for k in ('5000','10000'))
            assert weak==(fit['reason']=='weak')
        assert (n==30000)==(fit['reason']=='complete')
        return trace['0']


def lossless(out,freq,report,stats):
    """Rebuild optimal lengths as parent links, then emit every serial bit."""
    import heapq
    import zlib
    raw = {k:(out/(k+'.bin')).read_bytes() for k in ('literal','huffman','deflate')}
    assert stats['bytes']=={k:len(v) for k,v in raw.items()}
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
    assert raw['huffman'][:len(freq)]==bytes(lengths)
    assert stats['book']==len(freq)
    order = np.argsort(lengths,kind='stable')
    value = 0
    width = max(lengths)
    codes = [None]*len(freq)
    for i in order:
        codes[i] = [(value>>(width-j-1))&1 for j in range(lengths[i])]
        value += 1<<(width-lengths[i])
    assert value==(1<<max(lengths))
    pos,compressed = len(freq),0
    for i,row in enumerate(report):
        direct = sum(int(t)<<(j*14) for j,t in enumerate(row)).to_bytes(448,'little')
        assert direct==raw['literal'][448*i:448*(i+1)]
        payload = np.packbits([b for t in row for b in codes[t]]).tobytes()
        block = len(payload).to_bytes(2,'little')+payload
        assert raw['huffman'][pos:pos+len(block)]==block
        pos += len(block)
        size = int.from_bytes(raw['deflate'][compressed:compressed+2],'little')
        data = raw['deflate'][compressed+2:compressed+size+2]
        assert size==len(data) and zlib.decompress(data)==row.astype('<u2').tobytes()
        compressed += size+2
        assert stats['sizes'][i]==[len(block),size+2]
    assert len(raw['literal'])==448*len(report)
    assert len(raw['huffman'])==pos and len(raw['deflate'])==compressed


def decision(r,hits):
    draw = np.random.default_rng(3571).choice(512,size=(5000,512))
    expected = {}
    for a,b in [('Three3','Control3'),('Three3','Hybrid'),('Three3','Learned'),('Four4','Control4')]:
        if a in hits and b in hits:
            delta = (hits[a].sum(1)-hits[b].sum(1))/256
            interval = np.percentile(delta[draw].mean(1),[2.5,97.5])
            expected[a+'-'+b] = dict(estimate=delta.mean(),ci95=interval.tolist())
    assert r['paired']==expected
    if any(r['training'].get(k,{}).get('steps')!=30000 for k in ('Three','Control')):
        assert r['decision']=='inconclusive'
        return
    n = hits['Three3'].size
    correct = hits['Three3'].sum()
    checks = dict(accuracy=10*correct>=9*n,donor=10*(correct-r['arms']['Three3']['shuffle']*n)>=3*n,
                  improves=expected['Three3-Control3']['ci95'][0]>0)
    assert r['checks']==checks and r['decision']==('success' if all(checks.values()) else 'negative')


def audit(out,f257,f266,f280,f319,f324,f343):
    from audit291 import check_dictionary,unpack
    s,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    assert s['spec_sha256']==digest(SPEC) and '4090' in s['device']
    spec = load(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for row,fact in zip(spec['input']+spec['control']+spec['measurement'],s['observations'],strict=True):
        assert row['group']==fact['group'] and row['metric']==fact['metric']
        assert row['op']=='==' and row['limit']==fact['value']==0 and fact['count']>=row['min_count']
    for key,v in s['code'].items():
        assert digest(HERE/(key+'.py'))==v
    folders = dict(f257=f257,f266=f266,f280=f280,f319=f319,f324=f324,f343=f343)
    for name,folder in folders.items():
        stats = load(folder/'verified.json')
        assert s[name]==digest(folder/'verified.json') and stats==load(folder/'scores.json')
        assert digest(folder/'setup.json')==stats['setup']
    f = load(f257/'verified.json')
    for k,v in f['splits'].items():
        assert digest(f257/(k+'.bin'))==v['sha']
    freq = f['splits']['train']['frequencies']
    top = np.argsort(-np.asarray(freq),kind='stable')[:100]
    cfg,rates = draws(np.fromfile(f257/'train.bin',dtype='<u2'))
    assert cfg==s['draws']
    val = np.fromfile(f257/'validation.bin',dtype='<u2',count=64*1536).reshape(64,1536)[:,:256]
    report = np.fromfile(f257/'report.bin',dtype='<u2',count=512*3072).reshape(512,3072)[:,:256]
    assert len(np.unique(report,axis=0))==512 and len(np.unique(report))==3930
    prev = load(f324/'verified.json')
    assert digest(f324/'Random/Mean.pt')==prev['training']['Random']['weights']
    assert digest(f324/'Random.npz')==prev['raw']['Random']
    marker = 'Random_512_128_4.npz'
    assert digest(f343/marker)==load(f343/'verified.json')['raw'][marker]
    for key,path in [('Control',f324/'Random.npz'),('Four',f343/marker)]:
        with np.load(path) as z:
            y = z['pred'][4,0] if key=='Control' else z['pred'][:,:256]
            assert s['baseline'][key]==[(y==report).mean(),(np.roll(y,256,axis=0)==report).mean()]
    assert s['legacy_device']==load(f319/'setup.json')['device'] and '3090' in s['legacy_device']
    assert s['baseline']['Hybrid']==1 and s['baseline']['Learned']>=.99
    assert r['literal']['bytes']==s['literal_bytes']
    lossless(out,freq,report,r['literal'])
    names = {k+str(b) for k in r['training'] for b in (3,4,16)}|{'Hybrid','Learned'}
    assert set(r['arms'])==names
    costs = load(out/'agreement.json')
    assert set(costs)==names and all(0<=v<=1e-5 for v in costs.values())
    expected = {k+ext for k in names for ext in ('.bin','.npz')}|{'literal.bin','huffman.bin','deflate.bin'}
    assert set(r['raw'])==expected
    for k in expected:
        assert digest(out/k)==r['raw'][k]
    first = []
    for name,fit in r['training'].items():
        first.append(check_fit(out,name,fit,rates,val))
        np.testing.assert_array_equal(first[0],first[-1])
    hits = {}
    for key,stat in r['arms'].items():
        with np.load(out/(key+'.npz')) as z:
            data = dict(z)
        row = stat.copy()
        model = row.pop('weights')
        if key in ('Hybrid','Learned'):
            folder = f280 if key=='Hybrid' else f319
            name,bits,span = key,1.5,64
            past = load(folder/'verified.json')['updates'][key]
            assert digest(folder/(key+'.pt'))==past['weights'] and digest(folder/(key+'.npz'))==past['raw']
            if key=='Hybrid':
                packet = pack_reference(data['root'].view('<f2'),key)
            else:
                check_dictionary(data)
                codes = unpack(data['wire'])
                packed = (codes[:,0]+4096*codes[:,1]).astype('<u4').view('u1')
                packet = packed.reshape(-1,32,4)[:,:,:3].copy().reshape(-1,96)
        else:
            folder,span = out,128
            name = next(k for k in r['training'] if key.startswith(k))
            bits = int(key[len(name):])
            source = data['root'].view('<f2').reshape(-1,2,256)
            packet = reference(source,bits)
            with np.load(out/(name+'16.npz')) as z:
                np.testing.assert_array_equal(data['root'],z['root'])
        assert model==(folder/(name+'.pt')).stat().st_size
        assert (out/(key+'.bin')).read_bytes()==packet.tobytes()
        assert row.pop('total')==packet.nbytes+model
        scored = {k:data[k].reshape(report.shape) for k in ('pred','donor')}
        scored.update(wire=data['wire'].reshape(len(report),-1),loss=data['cost'].reshape(report.shape))
        hit = hits[key] = scored['pred']==report
        for n in (64,128):
            assert row.pop('exact'+str(n))==np.count_nonzero(hit.reshape(-1,n).sum(1)==n)
        recount(scored,row,report,top,packet.reshape(len(report),-1),256,span,bits,packet.nbytes//len(report))
    decision(r,hits)
    print('F357 independent recount passed',r['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    audit(*map(Path,sys.argv[1:]))

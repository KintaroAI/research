"""F279. CPU metrics and an independent recount of actual packet substitutions."""
from hashlib import sha256
import math
from pathlib import Path
import sys
import numpy as np

from audit257 import digest,load
from audit259 import _collisions
import audit263

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00267-subword-depth.json'
ARMS = ('Copied','Trained')
SIZES = (8,16,32,64,128,256)


def oracle():
    audit263._oracle()
    for d in range(1,6):
        rows = np.arange(4*256).reshape(-1,8<<d)
        children = rows.reshape(-1,2,4<<d)
        assert np.array_equal(children.reshape(rows.shape),rows)
        assert not (children[:,::-1].reshape(rows.shape)==rows).any()


def archive(f263,ids,wire,pred):
    with np.load(f263/'Mean.npz') as original:
        np.testing.assert_array_equal(ids,original['ids'][::4])
        messages = original['wire3'][::4]
        earlier = original['pred'][3,0,::4]
    return dict(accuracy=float((pred==ids).mean()),prior=float((earlier==ids).mean()),
                packet_changes=int((messages!=wire).any(axis=1).sum()),
                token_changes=int((pred!=earlier).sum()))


def frequent(f257):
    freq = load(f257/'verified.json')['splits']['train']['frequencies']
    return np.argsort(-np.asarray(freq),kind='stable')[:100]


def stop(history,i,budget=False):
    def weak(level,a,b):
        return all(history[str(j)][level]['acc']-history[str(j)][level]['shuffle']<.10 for j in (a,b))
    if i==10000 and (all(history[str(j)][3]['acc']<.80 for j in (5000,10000)) or weak(4,5000,10000)):
        return 'short_depths'
    if i==30000 and weak(5,20000,30000):
        return 'root'
    return 'budget' if budget else 'complete'


def validation(pred,ids):
    assert pred.shape==(6,2,*ids.shape)
    np.testing.assert_array_equal(pred[:,1],np.roll(pred[:,0],len(ids)//2,axis=1))
    return [dict(acc=float((p[0]==ids).mean()),shuffle=float((p[1]==ids).mean())) for p in pred]


def measure(raw,frequent):
    ids,pred,loss = (raw[k] for k in ('ids','pred','loss'))
    n = len(ids)
    assert ids.shape==(n,256) and pred.shape==loss.shape==(6,4,n,256)
    assert np.isfinite(loss).all() and loss.min()>=0 and pred.min()>=0 and pred.max()<10000
    common = np.isin(ids,frequent)
    assert 0<common.sum()<ids.size
    levels,descent = [],{}
    for d,size in enumerate(SIZES):
        wire = raw[f'wire{d}']
        assert wire.shape==(ids.size//size,1024) and wire.dtype==np.uint8
        level = dict(size=size,packets=256//size,usage=_collisions(ids.reshape(-1,size),wire))
        for k,kind in enumerate(audit263.TESTS):
            hits = pred[d,k]==ids
            level[kind] = dict(acc=float(hits.mean()),bits=float(loss[d,k].mean()),
                exact=float(hits.reshape(-1,size).all(1).mean()),leaves=float(hits.reshape(-1,8).all(1).mean()),
                block=float(hits.all(1).mean()),positions=hits.reshape(-1,size).mean(0).tolist(),
                quarters=hits.reshape(n,4,64).mean((0,2)).tolist(),
                top100=float(hits[common].mean()),tail=float(hits[~common].mean()))
        for j in range(d):
            key = f'{d}{j}'
            descent[key] = audit263.children(raw['down'+key],raw[f'wire{j}'])
        levels.append(level)
    return dict(levels=levels,descent=descent,frequent=int(common.sum()),total=ids.size)


def shortcuts(pred,ids,mode):
    """Every retained position gets a turn. Compute expected per-block accuracy."""
    out = {}
    for name,x in pred.items():
        for d in (3,4):
            size = SIZES[d]
            truth,y = [a.reshape(len(ids),-1,size) for a in (ids,x[d])]
            copies = (y[:,:,None,:]==truth[:,None,:,:]).mean(axis=(1,2,3))
            count = y.shape[1]
            fill = ((y==truth).mean((1,2))+(count-1)*(truth==mode).mean((1,2)))/count
            out[f'{name}{size}_repeat'] = copies
            out[f'{name}{size}_fill'] = fill
    return out


def intervals(changes):
    n = len(next(iter(changes.values())))
    draw = np.random.default_rng(2791).integers(n,size=(5000,n))
    return {key:dict(estimate=float(y.mean()),ci95=np.quantile(y[draw].mean(1),[.025,.975]).tolist())
            for key,y in changes.items()}


def summary(pred,ids,mode,arms,training):
    before,after = [(pred[k]==ids).mean(axis=2) for k in ARMS]
    simple = shortcuts(pred,ids,mode)
    diff = {str(m):after[d]-before[d] for d,m in enumerate(SIZES)}
    for d,m in enumerate(SIZES[:-1]):
        diff['root_minus_Copied'+str(m)] = after[5]-before[d]
        diff['root_minus_Trained'+str(m)] = after[5]-after[d]
    diff.update({'root_minus_'+k:after[5]-v for k,v in simple.items()})
    paired = intervals(diff)
    levels = arms['Trained']['levels']
    checks = dict(root=float(after[5].mean())>=.9,
                  reference=float((after[5]-before[3]).mean())>=-.1,
                  retained=float(after[3].mean())>=.95,
                  donor=all(x['clean']['acc']-x['shuffle']['acc']>=.30 for x in levels),
                  copied=paired['256']['ci95'][0]>0,
                  shortcuts=all(paired['root_minus_'+k]['ci95'][0]>0 for k in simple))
    reason = training['reason']
    verdict = 'success' if reason=='complete' and all(checks.values()) else 'negative'
    return dict(decision='inconclusive' if reason=='budget' else verdict,checks=checks,
                paired=paired,shortcuts={k:float(v.mean()) for k,v in simple.items()},mode=int(mode))


def inputs(out,f257,f263):
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    setup = load(out/'setup.json')
    spec = load(SPEC)
    assert '3090' in setup['device'] and setup['spec_sha256']==digest(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    rules = spec['input']+spec['control']+spec['measurement']
    for rule,fact in zip(rules,setup['observations'],strict=True):
        assert rule['group']==fact['group'] and rule['metric']==fact['metric']
        assert rule['min_count']<=fact['count'] and rule['limit']==fact['value']==0
    for name,h in setup['code'].items():
        assert digest(HERE/(name+'.py'))==h
    for f,key in ((f257,'f257'),(f263,'f263')):
        old = load(f/'verified.json')
        assert old==load(f/'scores.json') and setup[key]==digest(f/'verified.json')
        assert old['setup']==digest(f/'setup.json')
    for k,item in load(f257/'verified.json')['splits'].items():
        assert digest(f257/(k+'.bin'))==item['sha']
    assert load(f263/'setup.json')['f257']==setup['f257']
    old = load(f263/'verified.json')['updates']['Mean']
    assert old['weights']==digest(f263/'Mean.pt') and old['raw']==digest(f263/'Mean.npz')
    error = load(out/'agreement.json')
    assert set(error)==set(result['arms'])==set(result['raw'])==set(ARMS)
    assert all(0<=v<=1e-5 for v in error.values())
    return setup,result


def schedule(out,f257,setup,info):
    n = (f257/'train.bin').stat().st_size//2
    draw = np.random.default_rng(2791).integers(0,n-255,size=480000)
    assert sha256(draw).hexdigest()==setup['starts']
    assert digest(out/'updates.npz')==info['log'] and digest(out/'Mean.pt')==info['weights']
    steps = info['steps']
    assert 1000<=steps<=60000 and steps%1000==0
    with np.load(out/'updates.npz') as data:
        clock = data['timings']
        assert clock.shape==(steps//1000,) and (np.diff(clock)>0).all()
        assert 0<clock[0]<=clock[-1]<=info['seconds']<5400 and (clock[:-1]<4200).all()
        np.testing.assert_array_equal(data['starts'],draw.reshape(-1,8)[:steps])
        rates = [(.00015*i/1000 if i<=1000 else
                  .000015+.0000675*(1+math.cos(math.pi*(i-1000)/59000))) for i in range(1,steps+1)]
        np.testing.assert_array_equal(data['rates'],np.array(rates,dtype='f4'))
        log = data['log']
        assert log.shape==(steps,13) and np.isfinite(log).all() and log[:,1].min()>0
        assert log[:,2:8].min()>=0 and log[:,8:].min()>-.002 and log[:,8:].max()<2.002
        np.testing.assert_allclose(log[:,0],log[:,2:8].mean(1)+.5*log[:,8:].mean(1),rtol=1e-6,atol=1e-6)
        ids = np.fromfile(f257/'validation.bin',dtype='<u2')
        val = np.stack([ids[i:i+256] for i in range(0,64*1536,1536)])
        h = info['history']
        assert set(h)=={str(i) for i in (0,500,2000,5000,10000,20000,30000,40000,50000,60000,steps) if i<=steps}
        for k,y in h.items():
            assert data[k].dtype==np.uint16 and y==validation(data[k],val)
        weak = lambda a,b,d: all(h[str(i)][d]['acc']-h[str(i)][d]['shuffle']<.1 for i in (a,b))
        early = steps>=10000 and (weak(5000,10000,4) or all(h[k][3]['acc']<.8 for k in ('5000','10000')))
        late = steps>=30000 and weak(20000,30000,5)
        if early:
            assert steps==10000 and info['reason']=='short_depths'
        elif late:
            assert steps==30000 and info['reason']=='root'
        elif steps<60000:
            assert clock[-1]>=4200 and info['reason']=='budget'
        else:
            assert info['reason']=='complete'


def recount(raw,item):
    ids,pred,loss = raw['ids'],raw['pred'],raw['loss']
    assert pred.dtype==np.uint16 and ids.dtype==np.int64 and loss.dtype==np.float64
    assert (loss[pred!=ids]>=.99999999).all()
    audit263._edges(raw,item['descent'])
    rates = []
    for d,width in enumerate(SIZES):
        wire = raw[f'wire{d}']
        answers = pred[d].reshape(4,-1,width)
        np.testing.assert_array_equal(answers[1],np.roll(answers[0],len(wire)//2,axis=0))
        outputs = {}
        for i,p in enumerate(wire):
            x,y = p.tobytes(),wire[i-len(wire)//2].tobytes()
            for k,message in enumerate([x,y,y[:512]+x[512:],x[:512]+y[512:]]):
                choice = answers[k,i].tobytes()
                assert outputs.setdefault(message,choice)==choice
        for k,kind in enumerate(audit263.TESTS):
            errors = (ids!=pred[d,k]).reshape(-1,8).sum(axis=1)
            stats = item['levels'][d][kind]
            assert stats['acc']==1-int(errors.sum())/ids.size
            assert stats['exact']==(errors.reshape(-1,width//8).sum(1)==0).mean()
            assert stats['leaves']==(errors==0).mean()
            assert stats['block']==(errors.reshape(-1,32).sum(1)==0).mean()
            assert abs(stats['bits']-math.fsum(loss[d,k].flat)/ids.size)<1e-10
        rates.append((answers[0].reshape(ids.shape)==ids).mean(1))
    return np.stack(rates)


def independent(result,answers,rates,ids,mode):
    draws = np.random.default_rng(2791).choice(len(ids),size=(5000,len(ids)))
    a,b = rates['Copied'],rates['Trained']
    def gain(key,x):
        expected = np.percentile(x[draws].mean(axis=1),[2.5,97.5])
        item = result['paired'][key]
        assert item['estimate']==x.mean()
        np.testing.assert_allclose(item['ci95'],expected,rtol=0,atol=1e-12)
        return expected[0]>0
    checks = [gain(str(w),b[i]-a[i]) for i,w in enumerate(SIZES)]
    simple = []
    for name in ARMS:
        for d in (3,4):
            width = 8<<d
            parts = np.split(answers[name][d],256//width,axis=1)
            for kind in ('repeat','fill'):
                each = []
                for j,part in enumerate(parts):
                    z = np.tile(part,(1,len(parts))) if kind=='repeat' else np.full_like(ids,mode)
                    z[:,j*width:(j+1)*width] = part
                    each.append((z==ids).mean(axis=1))
                acc = np.mean(each,axis=0)
                label = f'{name}{width}_{kind}'
                assert result['shortcuts'][label]==acc.mean()
                simple.append(gain('root_minus_'+label,b[5]-acc))
    donor = result['arms']['Trained']['levels']
    passed = (b[5].mean()>=.9 and a[3].mean()-b[5].mean()<=.1 and b[3].mean()>=.95
              and all(v['clean']['acc']-v['shuffle']['acc']>=.30 for v in donor)
              and checks[5] and all(simple))
    expected = 'inconclusive' if result['training']['reason']=='budget' else (
        'success' if passed and result['training']['steps']==60000 else 'negative')
    assert expected==result['decision']


def audit(out,f257,f263):
    oracle()
    setup,r = inputs(out,f257,f263)
    schedule(out,f257,setup,r['training'])
    stream = np.fromfile(f257/'report.bin',dtype='<u2')
    ids = np.stack([stream[i:i+256] for i in range(0,512*3072,3072)])
    f = frequent(f257)
    rates,answers = {},{}
    for name in ARMS:
        path = out/(name+'.npz')
        assert digest(path)==r['raw'][name]
        with np.load(path) as data:
            raw = dict(data)
        np.testing.assert_array_equal(raw['ids'],ids)
        if name=='Copied':
            old = archive(f263,ids[:,:64],raw['wire3'][::4],raw['pred'][3,0,:,:64])
            assert old==setup['archive'] and old['accuracy']>=.95
        item = measure(raw,f)
        assert r['arms'][name]==item
        rates[name] = recount(raw,item)
        answers[name] = raw['pred'][:,0].copy()
        del raw
    assert r['mode']==f[0]
    assert summary(answers,ids,f[0],r['arms'],r['training'])['checks']==r['checks']
    independent(r,answers,rates,ids,f[0])
    print('F279 CPU recount passed',r['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    audit(*map(Path,sys.argv[1:]))

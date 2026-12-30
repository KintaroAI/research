"""F299. Rebuild the raw adjacency schedule and recount packet tests without a model."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import digest,load
from audit283 import close,check_text
import audit284 as story
import audit290 as animal

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00287-subword-adjacent.json'
ARMS = ('Adjacent','Rotate','Protected')
CONTROLS = ('Mean','Trigram','Next','Synopsis')
HISTORY = {'0','256','1024','2048','4096','8192'}


def bindings(out,f257,f263,f278,f290):
    cfg,data = load(out/'setup.json'),load(out/'verified.json')
    assert data==load(out/'scores.json') and data['setup']==digest(out/'setup.json')
    task = load(SPEC)
    assert cfg['spec_sha256']==digest(SPEC) and '3090' in cfg['device']
    assert task['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==h
    for g,x in zip(task['input']+task['control']+task['measurement'],cfg['observations'],strict=True):
        assert (g['group'],g['metric'])==(x['group'],x['metric'])
        assert g['min_count']<=x['count'] and g['op']=='==' and g['limit']==x['value']==0
    prior = {}
    for n,path in [(257,f257),(263,f263),(278,f278),(290,f290)]:
        record = prior[n] = load(path/'verified.json')
        assert digest(path/'verified.json')==cfg[f'f{n}'] and record==load(path/'scores.json')
        assert record['setup']==digest(path/'setup.json')
        if n!=257:
            assert load(path/'setup.json')['f257']==cfg['f257']
    for k,x in prior[257]['splits'].items():
        assert digest(f257/(k+'.bin'))==x['sha']
    for k,ext in [('weights','.pt'),('raw','.npz')]:
        assert digest(f263/('Mean'+ext))==prior[263]['updates']['Mean'][k]
    for key in ('inputs.npz','labels.npz'):
        assert digest(f278/key)==prior[278]['raw'][key]
    for tag in ('panel','detail',*CONTROLS):
        assert digest(f290/(tag+'.npz'))==prior[290]['raw'][tag]
    fields = ('','-val','-random','-hard','-report','-updates')
    assert set(data['raw'])=={'offsets'}|{a+s for a in ARMS for s in fields}
    for tag,h in data['raw'].items():
        assert digest(out/(tag+'.npz'))==h
    assert set(data['training'])==set(data['recall'])==set(ARMS)
    assert set(data['views'])==set(ARMS+CONTROLS)
    for name in ARMS:
        assert digest(out/(name+'.pt'))==data['training'][name]['weights']
    return cfg,data,prior


def draw(train):
    """Use Python sets of exact bytes instead of sorting the two sets of row keys."""
    assert train.dtype==np.dtype('<u2')
    ix = np.random.default_rng(2991).choice(len(train)-79,size=1280*256,replace=False)
    assert len(set(ix.tolist()))==len(ix) and ix.min()>=0 and ix.max()+79<len(train)
    spans = np.lib.stride_tricks.sliding_window_view(train,80)
    chosen = []
    for group in ix.reshape(-1,256):
        block = spans[group]
        if len(set(map(bytes,block[:,:64])))==len(set(map(bytes,block[:,64:])))==256:
            chosen.append(group)
    assert len(chosen)>=1024
    starts = np.stack(chosen[:1024])
    rows = spans[starts]
    assert rows.shape==(1024,256,80)
    assert (rows[:,:,64:]!=rows[:,np.arange(256)-1,64:]).any(2).all()
    np.testing.assert_array_equal(train[starts+63],rows[:,:,63])
    np.testing.assert_array_equal(train[starts+64],rows[:,:,64])
    return starts,rows


def inputs(out,f257,cfg):
    train = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    offset,rows = draw(train)
    with np.load(out/'offsets.npz') as saved:
        assert saved['starts'].dtype==np.int64
        np.testing.assert_array_equal(offset,saved['starts'])
    assert sha256(offset).hexdigest()==cfg['offsets']
    assert sha256(np.ascontiguousarray(rows)).hexdigest()==cfg['stream']


def training(out,f257,f263,data):
    rng = np.random.default_rng(2831)
    order = np.concatenate([rng.permutation(1024) for _ in range(8)])
    check = np.repeat(np.arange(256).reshape(8,32),1024,axis=0)
    step = np.arange(1,8193)
    rates = .00005*np.where(step<=256,step/256,.55+.45*np.cos(np.pi*(step-256)/7936))
    original = torch.load(f263/'Mean.pt',map_location='cpu',weights_only=True)
    val = np.fromfile(f257/'validation.bin',dtype='<u2')[384*np.arange(256)[:,None]+np.arange(64)]
    first,centers = {},{}
    initial = data['training']['Adjacent']['history']['0']['live']
    for name in ARMS:
        rec = data['training'][name]
        assert rec['steps']==8192 and set(rec['history'])==HISTORY and 0<rec['seconds']<=7500
        assert rec['history']['0']==dict(live=initial,archive=initial)
        for measures in rec['history'].values():
            for x in ('live','archive'):
                v = measures[x]
                assert 0<=v['exact']<=v['leaf']<=v['token']<=1
        with np.load(out/(name+'-updates.npz')) as a:
            np.testing.assert_array_equal(a['order'],order)
            np.testing.assert_array_equal(a['index'],check)
            np.testing.assert_array_equal(a['rates'],rates.astype('f4'))
            seen = a['order'][:,None]*256+a['index']
            np.testing.assert_array_equal(np.sort(seen.ravel()),np.arange(1024*256))
            log = a['stats'].astype(float)
        assert log.shape==(8192,8 if name=='Protected' else 3)
        assert np.isfinite(log).all() and log.min()>=0 and log[[0,-1]].min()>0
        first[name] = log[0]
        if name=='Protected':
            np.testing.assert_allclose(log[:,0],log[:,1]+log[:,4:].sum(1),rtol=1e-6,atol=1e-6)
            np.testing.assert_allclose(log[0,[1,3]],first['Adjacent'][[0,2]],rtol=1e-5,atol=1e-6)
            np.testing.assert_allclose(log[0,4:6],log[0,6:],rtol=1e-5,atol=1e-6)
        state = torch.load(out/(name+'.pt'),map_location='cpu',weights_only=True)
        assert all(torch.isfinite(x).all() for x in state.values())
        assert any(k.startswith('key.') for k in state)
        for k in ('positions','queries'):
            assert torch.equal(state['tree.'+k],original[k])
        assert not torch.equal(state['tree.base.table.weight'],original['base.table.weight'])
        with np.load(out/(name+'-val.npz')) as archive:
            for k,n in [('qroot',1024),('proot',256),('qwire',1024),('pwire',256)]:
                story.packet(archive[k],n)
            assert story.fidelity(archive['pp'],val)==rec['history']['8192']['live']
            story.fidelity(archive['qp'],val.reshape(-1,16))
            center = archive['qwire'].view('<f2').astype(float).mean(0)
            centers[name] = sha256(center).hexdigest()
    return centers


def retained(out,f257,f263,data):
    """The 3090 F263 reference must agree across arms, allowing the 4090 replay tolerance."""
    ids = np.fromfile(f257/'report.bin',dtype='<u2')[768*np.arange(2048)[:,None]+np.arange(64)]
    with np.load(f263/'Mean.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        legacy = a['pred'][3,0]
    reference = None
    values = {}
    for name in ARMS:
        with np.load(out/(name+'-report.npz')) as f:
            bank = dict(f)
        np.testing.assert_array_equal(bank['ids'],ids)
        for key in ('old','new'):
            story.packet(bank[key],2048)
        if reference is None:
            reference = bank['old'],bank['oo']
            assert np.mean(legacy==bank['oo'])>=.99
        np.testing.assert_array_equal(reference[0],bank['old'])
        np.testing.assert_array_equal(reference[1],bank['oo'])
        for key in ('on','nn'):
            np.testing.assert_array_equal(bank['donor_'+key],bank[key][(np.arange(2048)+1024)%2048])
        for old,new in [('oo','no'),('on','nn')]:
            known = {}
            for wire,output in [('old',old),('new',new)]:
                for packet,answer in zip(bank[wire],bank[output],strict=True):
                    assert known.setdefault(packet.tobytes(),answer.tobytes())==answer.tobytes()
        rates = {k:story.fidelity(bank[k],ids) for k in ('oo','on','no','nn','donor_on','donor_nn')}
        assert rates==data['recall'][name]
        values[name] = all(rates[k]['token']>=.95 and
                           rates[k]['token']-rates['donor_'+k]['token']>=.30 for k in ('on','nn'))
    return values


@lru_cache(maxsize=4)
def story_draws(n):
    """Each resampled story gallery retains all eligible questions in both directions."""
    r = np.random.default_rng(2751)
    select = r.choice(n,size=(5000,n))
    return np.stack([np.bincount(row,minlength=n) for row in select]).astype(float)


def episode_counts(values,mask,record,weights=None):
    totals = np.where(mask,values,0.).sum(axis=(1,2))
    counts = mask.sum(axis=(1,2))
    ok = counts>0
    samples = story_draws(np.count_nonzero(ok))
    scores = (samples@totals[ok])/(samples@counts[ok])
    close(totals.sum()/counts.sum(),record['estimate'])
    close(np.percentile(scores,[2.5,97.5]),record['ci95'])
    close([values[:,d][mask[:,d]].mean() for d in range(2)],[record['forward'],record['backward']])
    if weights is not None:
        assert record['counts']==counts.tolist() and record['queries']==int(mask.sum())
        assert record['groups']==int(ok.sum())
        close(totals/np.maximum(1,counts),record['episodes'])
        assert record['strict']==np.count_nonzero(values[mask]==1)
        assert record['ties']==np.count_nonzero(weights.max(axis=3)[mask]<1)


def story_votes(sim,t,r,exact,records,raw=None,detail=None,targets=None):
    story.four(sim,t,records['four'])
    matrix = np.stack([sim,sim.swapaxes(1,2)],axis=1)
    truth = np.stack([t,t.argsort(1)],axis=1)
    correct = (np.arange(4)==truth[...,None])
    all_rows = np.ones(truth.shape,bool)
    tests = {'four':(np.ones(matrix.shape,bool),all_rows)}
    if (r>=0).all():
        alt = np.stack([r,r.argsort(1)],axis=1)
        allowed = correct|(np.arange(4)==alt[...,None])
        assert (allowed.sum(3)==2).all()
        tests['two'] = (allowed,all_rows)
        if exact.any():
            # Convert the forward mask to physical reverse order using one-hot answers.
            reverse = (correct[:,0]&exact[:,:,None]).any(axis=1)
            tests['exact_two'] = (allowed,np.stack([exact,reverse],axis=1))
    else:
        assert (r==-1).all() and not exact.any()
    assert set(records)==set(tests)
    for view,(allow,mask) in tests.items():
        limit = np.where(allow,matrix,-np.inf).max(3,keepdims=True)
        winners = allow&(matrix>=limit-1e-9)
        weights = winners/winners.sum(3,keepdims=True)
        hits = (weights*correct).sum(3)
        episode_counts(hits,mask,records[view],weights)
        if view=='two':
            expected = story.credit(sim,t,r)
            np.testing.assert_array_equal(hits,expected)
            if raw is not None:
                check_text(raw,raw,targets,t,r,expected,detail['two'])
        if raw is None:
            continue
        tag = 'four' if view=='four' else 'two'
        np.testing.assert_array_equal(raw[tag+'_votes'],weights)
        values = {}
        for d,kind in enumerate(('passage','query')):
            bank = raw['pp' if d==0 else 'qp'].reshape(len(t),4,-1)
            right = truth[:,d]
            ix = np.arange(len(t))[:,None]
            gold = targets[d][ix,right]
            per_symbol = bank[:,None,:,:]==gold[:,:,None,:]
            match = per_symbol.all(3)
            active = match[ix,np.arange(4),right]
            exact_score = (weights[:,d]*match).sum(2)
            token_score = (weights[:,d]*per_symbol.mean(3)).sum(2)
            uniform = active/(4 if tag=='four' else 2)
            joint = active*hits[:,d]
            row = dict(available=active,uniform=uniform,joint=joint,gain=joint-uniform,
                       exact=exact_score,token=token_score)
            for k,v in row.items():
                values.setdefault(k,[]).append(v)
            selected = bank[ix,winners[:,d].argmax(2)]
            np.testing.assert_array_equal(selected,raw[tag+'_'+kind])
        assert set(values)==set(detail[view])
        for k,v in values.items():
            episode_counts(np.stack(v,axis=1),mask,detail[view][k])


def stories(out,f278,data):
    with np.load(f278/'inputs.npz') as a,np.load(f278/'labels.npz') as b:
        fields,labels = dict(a),dict(b)
    assert set(data['stories'])==set(data['roots'])=={'hard','random'}
    for split,n in [('random',512),('hard',128)]:
        p,q = [fields[split+'_'+tag] for tag in ('passages','queries')]
        assert p.shape==(n,4,64) and q.shape==(n,4,16)
        t,r,exact = [labels[split+'_'+tag] for tag in ('truth','rival','exact')]
        assert t.shape==r.shape==exact.shape==(n,4) and (np.sort(t,axis=1)==np.arange(4)).all()
        if split=='hard':
            assert (np.sort(r,axis=1)==np.arange(4)).all() and (r!=t).all()
            assert exact.sum()==334
        for name in ARMS:
            rec = data['stories'][split][name]
            sim,_ = story.key_matrix(out,name,split,rec)
            root = story.unprojected(out,name,split)
            with np.load(out/(name+'-'+split+'.npz')) as f:
                raw = dict(f)
            for field,truth in [('qp',q),('pp',p)]:
                story.fidelity(raw[field],truth.reshape(n*4,-1))
            coords = []
            for k,v in [('qwire','query'),('pwire','passage')]:
                x = raw[k].view('<f2').astype(float)
                centered = x-x.mean(0)
                gram = centered.T@centered
                spread = np.square(np.trace(gram))/np.square(gram).sum() if np.any(gram) else 0.
                np.testing.assert_allclose(spread,rec['spread'][v]['rank'],rtol=0,atol=1e-8)
                coords.append((x/np.linalg.norm(x,axis=1,keepdims=True)).reshape(n,4,512))
            plain = np.einsum('gid,gjd->gij',*coords)
            rotate = sim[:,:,[3,0,1,2]]
            close(plain,raw['plain'])
            close(rotate,raw['rotated'])
            story_votes(sim,t,r,exact,rec['key'],raw,rec['detail'],(p,q))
            for scores,metrics in [(plain,rec['plain']),(rotate,rec['rotated']),(root,data['roots'][split][name])]:
                story_votes(scores,t,r,exact,metrics)


def families(out,f290,data,prior,centers):
    with np.load(f290/'panel.npz') as raw:
        panel = dict(raw)
    with np.load(f290/'detail.npz') as f,np.load(f290/'Mean.npz') as original:
        np.testing.assert_array_equal(f['wire'],original['wire'][:336])
        exact = (f['decoded']==panel['ids'][0]).all(axis=1)
    assert panel['ids'].shape==(11,336,16) and exact.shape==(336,)
    freq = np.array(prior[257]['splits']['train']['frequencies'])
    old = load(f290/'setup.json')['centers']
    readings = {}
    for k in CONTROLS:
        assert data['views'][k]==prior[290]['views'][k]
        readings[k] = animal.check_view(f290,k,data,panel,exact,None,old,freq)
    for k in ARMS:
        with np.load(out/(k+'.npz')) as bank:
            story.packet(bank['wire'],11*336)
            assert bank['center'].shape==(512,)
        readings[k] = animal.check_view(out,k,data,panel,exact,None,centers,freq)
    for k in ('Adjacent','Protected'):
        x = data['views'][k]
        full = x['full']
        primary = full['intact']
        assert set(data['paired'][k])==set(readings)-{k}
        for other,difference in data['paired'][k].items():
            animal.estimate(readings[k]-readings[other],difference)
        checks = dict(accuracy=readings[k].mean()>=.4,lower=primary['ci95'][0]>.25,
                      sides=min(primary['directions']+primary['orientations'])>.25,
                      pool=full['pool']['p5']['estimate']>.25,neutral=full['over_neutral']['ci95'][0]>0,
                      spread=not x['spread']['collapsed'])
        for ref in ('Rotate','Mean','Trigram'):
            checks[ref] = data['paired'][k][ref]['ci95'][0]>0
        assert data['checks'][k]==checks and data['passed'][k]==all(checks.values())


def main(out,f257,f263,f278,f290):
    cfg,data,prior = bindings(out,f257,f263,f278,f290)
    inputs(out,f257,cfg)
    centers = training(out,f257,f263,data)
    keep = retained(out,f257,f263,data)
    stories(out,f278,data)
    families(out,f290,data,prior,centers)
    combined = data['passed']['Protected'] and keep['Protected'] and data['paired']['Protected']['Adjacent']['ci95'][0]>-.05
    assert data['combined']==combined
    assert data['decision']==('success' if data['passed']['Adjacent'] else 'negative')
    print('F299 CPU recount passed',data['decision'],'combined',combined)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    main(*map(Path,sys.argv[1:]))

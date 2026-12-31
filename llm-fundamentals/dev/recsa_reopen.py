"""F510. Compare exact and displaced addresses with matched virtual slots."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_aging as old
import recsa_expose as e
from subword_common import HERE,load,digest,write,observations,vector

SPEC = HERE.parent/'tasks/00498-recsa-reopen.json'
MODULES = old.MODULES+['recsa_reopen','recsa_expose','test_recsa_reopen','audit510']
eq = np.testing.assert_array_equal


def sources(args):
    f506 = args[-1]
    cfg,seq,data,model,base = old.sources(args[:-1])
    prev = load(f506/'setup.json')
    assert all(prev[k]==v for k,v in cfg.items())
    scores = load(f506/'verified.json')
    assert scores==load(f506/'scores.json') and scores['setup']==digest(f506/'setup.json')
    assert scores['raw']==digest(f506/'outputs.npz')
    cfg['f506'] = digest(f506/'verified.json')
    cfg['age_spec'] = cfg['spec_sha256']
    cfg['spec_sha256'] = digest(SPEC)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    raw = dict(tgt=data['tgt'],insert=data['insert'],chosen=data['chosen'])
    with np.load(f506/'outputs.npz') as a:
        for key,value in base.items():
            eq(value,a[key])
        raw['reference'] = a['reference']
        for case,key in [('Lead','Intact'),('Gap','Age4')]:
            for field in ('scores','first','cue','q'):
                raw[key+'_'+field] = a['Age4'+case+field]
    # The original F258 BPE may include a space on one occurrence only.
    pieces = [bytes.fromhex(v).removeprefix(b' ') for v in load(args[0]/'pieces.json')]
    raw['cue_ids'] = data['ids'][np.arange(128),:,data['cue']]
    for cue,target in zip(raw['cue_ids'].ravel(),raw['tgt'].ravel(),strict=True):
        assert pieces[cue] and pieces[cue]==pieces[target]
    return cfg,seq,data,model,raw


def addresses(raw,data):
    x,q,cue = old.prompt.extend(data,e.WIDTH,True)
    eq(q,raw['Age4_q'])
    eq(cue,raw['Age4_cue'])
    eq(q-e.GAP,data['q'])
    eq(cue,data['cue'])
    eq(x[:,0]!=x[:,1],np.arange(e.WIDTH)==cue[:,None])
    eq(x[np.arange(len(x)),:,cue],raw['cue_ids'])
    assert np.all((cue<data['insert'])&(data['insert']<=data['q']))
    record = e.age.layout(e.WIDTH,4)[q//128]
    target = cue//512
    slot = record[np.arange(len(q)),target]
    eq(slot[:,0],target*512)
    assert np.all(slot[:,1]==512) and (target<16).all()
    flat = e.age.plan(e.WIDTH,torch.device('cpu'),4)[4]
    np.testing.assert_allclose(flat[q//128,target].exp().numpy(),8.,rtol=1e-6)
    raw.update(cue=cue,q=q,slot=slot)
    for arm in e.ARMS:
        src,dst = e.places(cue,arm)
        assert np.all(src%8==0) and np.all(src//512==target)
        assert np.all(src+7<q) and np.all(dst+7<q)
        raw[arm+'_source'],raw[arm+'_position'] = src,dst
        starts = src[:,None]+np.arange(8)
        group = np.take_along_axis(x,starts[:,None,:],axis=2)
        raw[arm+'_tokens'] = group.astype('i2')
    eq(raw['TrueNear_position']-raw['TrueOld_position'],np.full_like(q,e.GAP))
    for side in ('Near','Old'):
        eq(raw['True'+side+'_position'],raw['Wrong'+side+'_position'])
    return x


def replay(model,data,raw):
    for case,key in [('Lead','Intact'),('Gap','Age4')]:
        answer = old.names(model,data,case,'Age4')
        for field,value in answer.items():
            eq(value,raw[key+'_'+field],strict=True)
    kept = old.strict(raw['Intact_scores'])*old.strict(raw['reference'])
    assert kept.sum()>=71 and old.strict(raw['reference']).sum()==78
    print('Age4 reference scores and first choices matched. Intact overlap',kept.sum(),flush=True)


def qualify(model,seq):
    from test_recsa_reopen import fixtures
    fixtures()
    x = seq[:2*e.WIDTH].view(2,-1)
    pos = torch.tensor([15931,16382],device='cuda')
    cue = torch.tensor([313,609],device='cuda')
    future = torch.arange(e.WIDTH,device='cuda')[None]>pos[:,None]
    y = torch.where(future,(x+217)%10000,x)
    for arm in e.ARMS:
        first = e.forward(model,x,pos,cue,arm)
        latter = e.forward(model,y,pos,cue,arm)
        for a,b in zip(first,latter,strict=True):
            assert torch.equal(a,b) and torch.isfinite(a).all()


def measure(model,x,a,arm):
    ids = torch.as_tensor(x.reshape(256,-1),device='cuda')
    pos = torch.as_tensor(a['q'].repeat(2),device='cuda')
    cue = torch.as_tensor(a['cue'].repeat(2),device='cuda')
    tgt = torch.as_tensor(a['tgt'].repeat(2,axis=0),device='cuda')
    scores,first,attention = [],[],[]
    for i in range(0,256,4):
        part = slice(i,i+4)
        z,read = e.forward(model,ids[part],pos[part],cue[part],arm)
        scores.append(z.double().log_softmax(-1).gather(-1,tgt[part])/np.log(2))
        first.append(z.argmax(-1))
        attention.append(read)
    a[arm+'_scores'] = torch.cat(scores).reshape(128,2,2).cpu().numpy()
    a[arm+'_first'] = torch.cat(first).reshape(128,2).cpu().numpy().astype('i2')
    a[arm+'_attention'] = torch.cat(attention).reshape(128,2,4,4,8).cpu().numpy()
    assert np.isfinite(a[arm+'_scores']).all() and np.isfinite(a[arm+'_attention']).all()
    print(arm,'pairs',old.strict(a[arm+'_scores']).sum(),flush=True)


@torch.no_grad()
def main(mode,out,*args):
    torch.set_float32_matmul_precision('highest')
    setup,seq,data,model,a = sources(args)
    x = addresses(a,data)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    frozen = vector(model)
    if mode=='preflight':
        qualify(model,seq)
        replay(model,data,a)
        assert torch.equal(frozen,vector(model))
        setup['observations'] = observations(SPEC,dict(archives=(0,6),addresses=(0,128),
                                         baseline=(0,128),literal=(0,4),causal=(0,4),verdict=(0,5)))
        write(path,setup)
        print('Exact controls, real and displaced positions, weights and suffix edits passed')
        return
    prior = load(path)
    assert all(prior[k]==v for k,v in setup.items()) and not any(z['value'] for z in prior['observations'])
    if mode=='verify':
        replay(model,data,a)
    for arm in e.ARMS:
        measure(model,x,a,arm)
        assert torch.equal(frozen,vector(model))
    file = out/'outputs.npz'
    if mode=='run':
        with file.open('xb') as f:
            np.savez(f,**a)
    else:
        with np.load(file) as saved:
            assert set(saved.files)==set(a)
            for k,v in a.items():
                eq(v,saved[k],strict=True)
    result = e.summary(a)
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(**result,setup=digest(path),raw=digest(file)))
    print(result['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))

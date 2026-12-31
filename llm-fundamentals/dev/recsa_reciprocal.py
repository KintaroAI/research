"""F536. Fit passage corrections with no universally attractive source."""
import sys
from pathlib import Path
import numpy as np
import torch
import recsa_branchread as src
import recsa_joint as train
import recsa_reciprocal_data as data
import recsa_reciprocal_stats as stats
import recsa_openroute as route
from recsa_mining import save
from subword_common import HERE,digest,load,write,observations,vector

MODULES=('recsa_reciprocal','recsa_reciprocal_data','recsa_reciprocal_stats','test_recsa_reciprocal','audit536')
SPEC=HERE.parent/'tasks/00524-recsa-reciprocal.json'
eq=np.testing.assert_array_equal


def sources(root):
    cfg,files,_,reader,pilot,panel,old=src.sources(root)
    cfg.update(parent=cfg['spec_sha256'],spec_sha256=digest(SPEC))
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    for n,s in [(522,'rerank'),(533,'branchread')]:
        p=files[n]=root/f'exp_{n:05d}/001_{s}'
        check=load(p/'verified.json')
        assert check==load(p/'scores.json') and digest(p/'setup.json')==check['setup']
        assert digest(p/'outputs.npz')==check['raw']
        setup=load(p/'setup.json')
        for k,v in setup['code'].items():
            assert digest(HERE/(k+'.py'))==v
            cfg['code'][k]=v
        assert setup['f520']==cfg['f520'] and setup['f441']==cfg['f441']
        cfg['f'+str(n)]=digest(p/'verified.json')
    assert all(setup['f'+str(n)]==cfg['f'+str(n)] for n in (528,529))
    prev=dict(np.load(files[533]/'outputs.npz'))
    for k in ['q','cue','tgt']:
        eq(prev[k],panel[k])
    for k in ('positions','borders'):
        eq(prev[k],old[k])
    check=load(files[522]/'verified.json')
    assert digest(files[522]/'lists.npz')==check['lists']
    assert digest(files[441]/'pairs.npz')==load(files[441]/'setup.json')['pairs']
    cp=files[522]/'joint-4096.pt'
    assert check['training']['checkpoint']==4096 and digest(cp)==check['training']['weights'][-1]
    hard=route.models(files[441],files[520],files[526])[1]
    joint=train.Correction(hard).cuda().eval()
    joint.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
    f257=root/'exp_00257/001_corpus'
    cfg['f257']=load(files[522]/'setup.json')['f257']
    assert cfg['f257']==load(files[528]/'setup.json')['f257']
    assert digest(f257/'verified.json')==cfg['f257']
    assert digest(f257/'train.bin')==load(f257/'verified.json')['splits']['train']['sha']
    groups,inputs=data.load_data(root,files[441],files[522])
    return cfg,files,reader,pilot,panel,old,prev,hard,joint,groups,inputs


def pilot_test(views,reader,files,pilot,panel,old,prev):
    from test_recsa_reciprocal import tests
    tests()
    src.verify_inputs(files,panel,old)
    src.qualify(reader,files,pilot,panel,old)
    sel={tag:prev['Residual'+tag+'_slots'][:8] for tag in ('Raw','Key')}
    f=route.forecasts(reader,{k:v[:8] for k,v in panel.items()},sel)
    for name in sel:
        for k in ['_scores','_first','_slots']:
            eq(f[name+k],prev['Residual'+name+k][:8])
    chosen=old['positions'][prev['ResidualRaw_idx']]
    assert (chosen//8==panel['cue'][:,None]//8).any(1).sum()==235
    for arm,z in views.items():
        result=(z['cos'][data.TRAIN:].argmax(1)==z['slot'][data.TRAIN:]).mean()
        assert result>.2
        print(arm,'validation check',result,flush=True)


@torch.no_grad()
def read(models,reader,panel,src,prev,r):
    ids=r['candidates']=prev['ResidualRaw_idx']
    r['prior']=src['value'][ids]
    r['cos']=(src['Hard_keys'][ids].astype(float)@src['Hard_queries'][...,None])[...,0]
    r['swap']=np.roll(np.arange(len(ids)),192)
    inp=dict(key=src['key'][ids],query=src['query'],cos=r['cos'])
    for name,model in models.items():
        val=train.score(model,inp,r['swap'])
        for kind,suffix in [('joint',''),('displaced','Swap')]:
            r[name+suffix+'_adjust']=val[kind]
    r.update(stats.choose(r))
    sel={a:route.address(panel['q'],src['positions'][r[a+'_id']]) for a in stats.POLICIES}
    r.update(route.forecasts(reader,panel,sel))
    for name in ['Raw','Key']:
        eq(r[name+'_id'],prev['Residual'+name+'_idx'][:,0])
        for end in ('_scores','_first','_slots'):
            eq(r[name+end],prev['Residual'+name+end])


def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.44)
    cfg,files,reader,pilot,panel,old,prev,hard,joint,r,views=sources(root)
    out.mkdir(parents=True,exist_ok=True)
    path=out/'setup.json'
    if mode=='preflight':
        pilot_test(views,reader,files,pilot,panel,old,prev)
        cfg['observations']=observations(SPEC,dict(archives=(0,4),assignments=(0,139264),
                       signal=(0,4),validation=(0,2),reader=(0,40),decisions=(0,5)))
        write(path,cfg)
        print('F536 admission checks passed',flush=True)
        return
    setup=load(path)
    assert all(setup[k]==v for k,v in cfg.items()) and all(g['value']==0 for g in setup['observations'])
    verify=mode=='verify'
    frozen=[vector(m) for m in (hard,joint,reader)]
    models={'Joint':joint}
    runs={}
    for name in data.METHODS:
        dest=out/name
        dest.mkdir(exist_ok=True)
        models[name],runs[name]=train.fit(mode,dest,hard,views[name])
    read(models,reader,panel,old,prev,r)
    for m,v in zip((hard,joint,reader),frozen):
        assert torch.equal(vector(m),v)
    report=stats.describe(r,prev)
    report.update(training=runs,raw=save(out/'outputs.npz',r,verify),setup=digest(path))
    print(report['tests'],flush=True)
    for name,row in report['summary'].items():
        print(name,row['hit'],row['wins'],row['both'],flush=True)
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))

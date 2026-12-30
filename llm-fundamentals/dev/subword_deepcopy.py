"""F324. Keep F279's tree and updates, start from F314 Eight and vary only the training symbols."""
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

import audit279 as scores
import subword_depth as depth
from subword_common import HERE,bind,digest,fingerprint,load,observations,stream,vector,write

SPEC = HERE.parent/'tasks/00312-subword-deepcopy.json'
MODULES = ['subword_depth','subword_tree','subword_codec','audit259','audit263','audit279',
           'subword_deepcopy','audit324','test_subword_deepcopy']
FITS = ('Random','Plain')


def prepare(source,starts):
    """One private row per draw. Distinct draws of the same passage receive independent edits."""
    clean = np.lib.stride_tricks.sliding_window_view(source,256)[starts.ravel()]
    assert clean.shape==(starts.size,256) and not np.shares_memory(clean,source)
    rows = clean.copy().reshape(-1,64)
    rng = np.random.default_rng(3241)
    pos = np.empty((len(rows),8),dtype='u1')
    for i in range(0,len(rows),8192):
        dest = pos[i:i+8192]
        ranks = rng.random((len(dest),64))
        dest[:] = np.sort(np.argpartition(ranks,7,axis=1)[:,:8],axis=1)
    assert np.all(pos[:,1:]>pos[:,:-1]) and pos.max()<64
    values = np.random.default_rng(3242).integers(10000,size=pos.shape,dtype='<u2')
    idx = np.arange(len(rows))[:,None]
    original = rows[idx,pos]
    rows[idx,pos] = values
    changed = int(np.count_nonzero(values!=original))
    assert np.count_nonzero(rows!=clean.reshape(-1,64))==changed
    assert np.array_equal(rows[idx,pos],values)
    material = dict(Random=rows.reshape(-1,256),Plain=clean)
    additions = np.bincount(values.ravel(),minlength=10000)
    manifest = dict(positions=fingerprint(pos),values=fingerprint(values),
                    rows={k:fingerprint(v) for k,v in material.items()},changed=changed,
                    added=values.size,least=int(additions.min()),most=int(additions.max()))
    return material,manifest


def inputs(f257,f279,f314):
    cfg = bind(f257,SPEC,MODULES)
    assert '4090' in cfg['device']
    for path,n in ((f279,279),(f314,314)):
        info,ref = load(path/'setup.json'),load(path/'verified.json')
        assert ref==load(path/'scores.json') and ref['setup']==digest(path/'setup.json')
        assert info['f257']==cfg['f257']
        for k in cfg['code'].keys() & info['code'].keys():
            assert info['code'][k]==cfg['code'][k]
        cfg[f'f{n}'] = digest(path/'verified.json')
    trained = load(f314/'verified.json')['updates']['Eight']
    assert trained['steps']==30000 and trained['weights']==digest(f314/'Eight.pt')
    assert trained['raw']==digest(f314/'Eight.npz')
    root = load(f279/'verified.json')
    assert root['training']['log']==digest(f279/'updates.npz')
    assert root['raw']['Trained']==digest(f279/'Trained.npz')
    src = stream(f257,'train')
    starts,rates = depth.schedule(len(src))
    with np.load(f279/'updates.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['starts'],starts)
        np.testing.assert_array_equal(z['rates'],rates)
    rows,draws = prepare(src,starts)
    cfg.update(starts=fingerprint(starts),rates=fingerprint(rates),draws=draws)
    return cfg,rows,rates


def qualify(out,prior,f257,report,cfg):
    # Reuse the complete Deep preflight against the starting Eight checkpoint.
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        depth.preflight(folder,f257,prior,{})
        checks = load(folder/'setup.json')
    counts = {row['group']:row['count'] for row in checks['observations']}
    assert all(row['value']==0 for row in checks['observations'])
    check = checks['archive']
    assert check['accuracy']>=.99 and check['packet_changes']==check['token_changes']==0
    n = int(np.isin(report,scores.frequent(f257)).sum())
    counts.update(schedule=480000,common=n,tail=report.size-n,
                  quarters=4,unique=len(np.unique(report,axis=0)))
    cfg.update(initial=checks['initial'],archive=check,
               observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    print('F314 alignment',check,'counts',counts,flush=True)
    write(out/'setup.json',cfg)


def decision(paired,levels,training):
    primary = paired['token256']
    checks = dict(gain=primary['estimate']>=.02,positive=primary['ci95'][0]>0,
                  retain=levels[3]['clean']['acc']>=.95,
                  isolation=all(x['clean']['acc']-x['shuffle']['acc']>=.30 for x in levels))
    valid = all(info['reason']=='complete' and info['steps']==60000 for info in training.values())
    return (('success' if all(checks.values()) else 'negative') if valid else 'inconclusive'),checks


def compare(pred,ids,arms,training,mode):
    changes,benchmark = {},{}
    for name in FITS:
        two = dict(Copied=pred['Start'],Trained=pred[name])
        measured = dict(Copied=arms['Start'],Trained=arms[name])
        benchmark[name] = scores.summary(two,ids,mode,measured,training[name])
    for key,name,control in [('','Random','Plain'),('change','Random','F279'),('start','Plain','F279')]:
        for d,width in enumerate(scores.SIZES):
            a,b = [(pred[k][d]==ids).reshape(len(ids),-1,width) for k in (name,control)]
            changes[key+'token'+str(width)] = a.mean((1,2))-b.mean((1,2))
            changes[key+'exact'+str(width)] = a.all(2).mean(1)-b.all(2).mean(1)
    paired = scores.intervals(changes)
    verdict,checks = decision(paired,arms['Random']['levels'],training)
    return dict(paired=paired,checks=checks,decision=verdict,benchmark=benchmark)


def run(mode,out,f257,f279,f314,prior):
    torch.set_float32_matmul_precision('highest')
    cfg,rows,rates = inputs(f257,f279,f314)
    report,val = [depth.panel(f257,key) for key in ('report','validation')]
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return qualify(out,prior,f257,report,cfg)
    known = load(out/'setup.json')
    initial = known.pop('initial')
    assert known.pop('archive') and known.pop('observations') and known==cfg
    verify = mode=='verify'
    if verify:
        original = load(out/'scores.json')
        training = original['training']
    else:
        training = {}
        assert not list(out.glob('*.npz')) and not any((out/name).exists() for name in FITS)
        for name in FITS:
            print('Training',name,flush=True)
            model = depth.fresh(prior)
            folder = out/name
            folder.mkdir()
            prepared = torch.as_tensor(rows[name],device='cuda',dtype=torch.int32)
            assert fingerprint(prepared.cpu().numpy().astype('<u2'))==cfg['draws']['rows'][name]
            # Offsets in the original stream are in inputs(). The 480k rows already follow
            # the F279 schedule, so consecutive indices here recover each batch in order.
            indices = np.arange(len(prepared)).reshape(-1,depth.BATCH)
            training[name] = depth.train(folder,model,prepared,val,indices,rates,initial)
            print(name,training[name]['steps'],training[name]['reason'],flush=True)
            del prepared,model
    arms,pred,errors,files = {},{},{},{}
    frequent = scores.frequent(f257)
    with np.load(f279/'Trained.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'],report)
        pred['F279'] = z['pred'][:,0].copy()
    for name in ('Start',*FITS):
        model = depth.fresh(prior)
        assert fingerprint(vector(model).cpu().numpy())==initial
        if name!='Start':
            trace = training[name]
            checkpoint = out/name/'Mean.pt'
            assert trace['weights']==digest(checkpoint)
            model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
            actual = depth.read_only(model,depth.write_tree(model,val))
            with np.load(out/name/'updates.npz',allow_pickle=False) as history:
                np.testing.assert_array_equal(actual,history[str(trace['steps'])])
        record,errors[name] = depth.evaluate(out,name,model,report,verify)
        arms[name] = scores.measure(record,frequent)
        pred[name] = record['pred'][:,0].copy()
        files[name] = digest(out/(name+'.npz'))
        print(name,[(x['clean']['acc'],x['clean']['exact']) for x in arms[name]['levels']])
        del model,record
    summary = compare(pred,report,arms,training,frequent[0])
    result = dict(setup=digest(out/'setup.json'),arms=arms,training=training,raw=files,**summary)
    if verify:
        assert original==result
        write(out/'agreement.json',errors)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print(result['decision'],result['checks'],result['paired']['token256'])


def main(mode,out,f257,f279,f314):
    assert mode in ('preflight','run','verify')
    # F279 named its incoming Mean pair Mean.pt/Mean.npz. Alias exactly F314 Eight
    # in a temporary directory to reuse its initialization and alignment checks.
    with tempfile.TemporaryDirectory() as directory:
        prior = Path(directory)
        for suffix in ('.pt','.npz'):
            (prior/('Mean'+suffix)).symlink_to((f314/('Eight'+suffix)).resolve())
        run(mode,out,f257,f279,f314,prior)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    main(sys.argv[1],*map(Path,sys.argv[2:]))

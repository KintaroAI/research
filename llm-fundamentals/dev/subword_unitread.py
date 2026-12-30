"""F397. Preserve the four F393 endpoints and isolate decoder input length."""
from pathlib import Path
import sys

import numpy as np
import torch

import bitdepth_wire as wire
import repairloss_terms as terms
import sidecue_repair as head
import subword_bitdepth as deep
import subword_repairloss as loss
import subword_sidecue as side
import subword_traverse as prior
import unitread_length as scale
from subword_common import HERE,bind,digest,load,observations,write
from subword_consequence import frozen_hash
from subword_open import store


SPEC = HERE.parent/'tasks/00385-subword-unitread.json'
MODULES = [*loss.MODULES,'unitread_length','subword_unitread','test_subword_unitread','audit397']
eq = np.testing.assert_array_equal


def inputs(f257,f348,f357,f381,f387,f393):
    cfg,tree,router,blend,pilot,ids,_ = loss.inputs(f257,f348,f357,f381,f387)
    old = load(f393/'setup.json')
    record = load(f393/'verified.json')
    assert record==load(f393/'scores.json') and record['setup']==digest(f393/'setup.json')
    for key,v in cfg.items():
        assert old[key]==v
    assert record['decision']!='inconclusive'
    assert digest(f393/'geometry.npz')==record['geometry']
    assert digest(f393/'results.npz')==record['readout']
    cfg.update(bind(f257,SPEC,MODULES))
    cfg.update(f393=digest(f393/'verified.json'))
    models = {'Blend':blend}
    cfg['steps'] = dict(Blend=16384)
    for key in terms.TRAIN:
        saved = record['training'][key]
        assert saved['steps']==(4000 if key=='Latent' else 16384)
        assert digest(f393/(key+'-steps.npz'))==saved['log']
        assert digest(f393/(key+'.pt'))==saved['weights']
        net = head.Repair('Side',(torch.zeros(4,512),torch.zeros(4,512)))
        net.load_state_dict(torch.load(f393/(key+'.pt'),map_location='cpu',weights_only=True))
        models[key] = net.eval().requires_grad_(False).cuda()
        cfg['steps'][key] = saved['steps']
    cfg['checkpoints'] = {k:frozen_hash(net) for k,net in models.items()}
    return cfg,tree,router,models,pilot,ids


def replay(tree,router,models,ids):
    q,a = prior.split(ids)
    packet = wire.pack(deep.encode(tree,ids),3)
    runs = [side.check_reads(tree,router,packet[i:i+512],q[i:i+512]) for i in range(0,len(q),512)]
    loc,sparse,known,original,direct = [
        (torch.cat(parts) if torch.is_tensor(parts[0]) else np.concatenate(parts)) for parts in zip(*runs,strict=True)]
    predictions,proof,rows,metrics = {},{},{},{}
    for suffix,features,baseline in (('',sparse,original),('Direct',known,direct)):
        words,gram = scale.reads(tree,models,features)
        eq(words['Unchanged'],baseline)
        place = np.broadcast_to(prior.SLOTS,loc.shape) if suffix else loc
        for key,v in words.items():
            predictions[key+suffix] = v
            ref = words[key[:-4]] if key.endswith('Unit') else baseline
            rows[key+suffix],metrics[key+suffix] = terms.score(place,v,a,ref)
        for key,v in gram.items():
            proof[key+suffix] = v
    correct = loc==prior.SLOTS
    for key in words:
        eq(predictions[key][correct],predictions[key+'Direct'][correct])
    stats = {k:scale.stats(measures) for k,measures in proof.items()}
    return loc,predictions,proof,rows,metrics,stats


def qualify(out,cfg,f381,f387,f393,loc,answers,rows,stats):
    with np.load(f381/'Three-steps.npz') as z:
        eq(z['16384'],loc)
    for k in scale.HEADS:
        old = f387/'Side-steps.npz' if k in ('Unchanged','Blend') else f393/(k+'-steps.npz')
        point = '0' if k=='Unchanged' else str(cfg['steps'][k])
        with np.load(old) as z:
            eq(answers[k+'Direct'],z[point])
    undo = float(np.mean(answers['AmplifiedUnitDirect']==answers['UnchangedUnitDirect']))
    assert undo>=.99
    assert rows['LatentDirect']['exact']==6 and rows['UnchangedDirect']['exact']==511
    same = {k:np.ones((16,2)) for tag in scale.ALL for k in (tag,tag+'Unit')}
    assert scale.compare(same)['decision']=='negative'
    same['Latent'] *= 0
    assert scale.compare(same)['decision']=='success'
    counts = dict(archives=6,steps=4,pilot=512,open=8192,original=5,path=loc.size,
                  undo=answers['UnchangedDirect'].size,unit=2*loc.size,angle=2*loc.size,cases=2)
    cfg.update(pilot=stats,undo=undo,observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    print('Unchanged re-normalization versus undo',undo,'Latent',stats['LatentDirect'],flush=True)
    write(out/'setup.json',cfg)


def run(mode,out,*folders):
    torch.set_float32_matmul_precision('highest')
    cfg,tree,router,models,pilot,ids = inputs(*folders)
    f381,f387,f393 = folders[-3:]
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
    else:
        setup = load(out/'setup.json')
        assert setup.keys()==cfg.keys()|{'observations','pilot','undo'}
        assert all(setup[k]==v for k,v in cfg.items())
    loc,answers,proof,rows,rates,stats = replay(tree,router,models,pilot if mode=='preflight' else ids)
    assert cfg['checkpoints']=={k:frozen_hash(net) for k,net in models.items()}
    side.check_frozen(cfg,tree,router)
    if mode=='preflight':
        return qualify(out,cfg,f381,f387,f393,loc,answers,rows,stats)
    verify = mode=='verify'
    with np.load(f393/'results.npz') as z,np.load(f393/'geometry.npz') as original:
        eq(loc,z['address'])
        for key in scale.HEADS:
            eq(proof[key+'Direct'][...,0],original[key][...,0])
            for suffix in ('','Direct'):
                eq(answers[key+suffix],z[key+suffix])
    readout = store(out,'results',dict(address=loc,**answers),verify)
    detail = store(out,'geometry',proof,verify)
    result = dict(setup=digest(out/'setup.json'),readout=readout,geometry=detail,
                  rows=rows,stats=stats,**scale.compare(rates))
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    for k in scale.ALL:
        print(k,rows[k],rows[k+'Unit'],flush=True)
    print('F397',result['decision'],result['paired'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9
    assert sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))

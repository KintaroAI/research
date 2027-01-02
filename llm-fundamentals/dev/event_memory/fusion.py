"""F673. Combine the F672 contextual pointers without tuning on the test sets."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from . import features, geometry, panel, pointer as ptr, writer
from .common import LENGTHS, configure, dump, gate, sha

ARMS = ('free','bound','locate')
DIGESTS = dict(local_context='4905c97ee22ebd4c0620a232535f04aee4ce2e0f465a915ea221c9df0441bbd8',
               e5_context='bd3dfe4bfd8d8d81ec2a5239e067df9c6711b1c041cad18b5df91362ff6bb527')


def get_models(base,e5,source,ids):
    models = {}
    tok = base/'exp_00257/001_corpus'
    for name,lookup,h in features.sources(base,e5,ids,ptr.vocabulary(tok)):
        if name not in DIGESTS:
            continue
        checkpoint = source/name/'pointer.pt'
        assert sha(checkpoint)==DIGESTS[name]
        assert json.loads((source/name/'feature.json').read_text())['sha']==h
        net = ptr.Pointer(lookup).cuda().eval()
        net.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
        models[name] = net.requires_grad_(False)
    return models


def calibrate(models,row,lex):
    # Fit scales on training clauses alone. The identities are unique there.
    gold = ptr.literal(row['y'],lex)
    x = row['x']
    mask = x[:,:,None]==gold[:,None,:]
    assert (mask.sum(1)==1).all()
    medians = {}
    for name,model in models.items():
        _,_,s = ptr.infer(model,x)
        true = (s*mask).sum(1)
        other = np.where(mask,-np.inf,s).max(1)
        medians[name] = np.median(true-other,axis=0).tolist()
        assert min(medians[name])>0
    return medians


def bind(x,v,priority=None):
    """Each child competes as one event. Carry priority only for separate localization."""
    n,k = x.shape
    s = v.astype('<f2').reshape(n,-1,8,3)
    at = s.argmax(2)+np.arange(k//8)[None,:,None]*8
    ids = np.take_along_axis(x,at.reshape(n,-1),axis=1).reshape(at.shape)
    wire = ptr.pack(ids,s.max(2))
    if priority is not None:
        assert priority.dtype==np.float32
    while wire.shape[1]>1:
        q = ptr.unpack(wire)[1].astype('f4').sum(-1) if priority is None else priority
        right = q[:,1::2]>q[:,::2]
        wire = np.where(right[...,None,None],wire[:,1::2],wire[:,::2])
        at = np.where(right[...,None],at[:,1::2],at[:,::2])
        if priority is not None:
            priority = np.where(right,priority[:,1::2],priority[:,::2])
    return wire[:,0],at[:,0],priority


def combine(x,mode,left,right):
    s = (left+right)*.5
    if mode=='free':
        wire,ix = ptr.reduce(x,s)
        ptr.flat(x,s,wire,ix)
        return wire,ix,s,None
    n,k = x.shape
    flat = s.astype('f2').astype('f4')
    if mode=='bound':
        q = flat
        priority = None
    else:
        assert mode=='locate'
        q = right
        priority = q.reshape(n,-1,8,3).max(2).sum(-1)
    wire,ix,extra = bind(x,s,priority)
    # A separate flat search over all leaves must give the same result.
    total = np.maximum.reduceat(q,np.arange(0,k,8),axis=1).sum(-1)
    best = total.argmax(1)
    off = best*8
    valid = (np.arange(k)[None,:]//8)==best[:,None]
    ptr.flat(x,np.where(valid[...,None],flat,-np.inf),wire,ix)
    assert (ix//8==best[:,None]).all() and np.all(off>=0)
    if extra is not None:
        assert np.array_equal(extra.ravel(),total.max(1))
    return wire,ix,s,extra


def panel_scores(models,scales,x,source=None,filename=None):
    scores = []
    for name,net in models.items():
        raw,_,s = ptr.infer(net,x)
        if source is not None:
            saved = np.load(source/name/filename)['wire'][:len(x)]
            assert np.array_equal(saved,raw)
        scores.append(s/np.asarray(scales[name],dtype='f4'))
    return scores


def compare(study,out,source):
    gold = study[64]['y']
    def hits(folder):
        pred = np.load(folder/'answers64.npz')['writer']
        return (pred==gold).all(1)
    originals = {a:hits(source/a) for a in DIGESTS}
    scores = {}
    for a in ARMS:
        folder = out/a
        ok = hits(folder)
        d = json.loads((folder/'decision.json').read_text())['writer']
        details = json.loads((folder/'results.json').read_text())['64']['writer']
        worst = min(details[f'f{f}_new']['quartets'] for f in range(4))
        changes = {}
        for label,base in originals.items():
            diff = (ok.astype(int)-base).reshape(96,-1).mean(1)
            boot = np.random.default_rng(673).choice(diff,(2000,96)).mean(1)
            changes[label] = dict(gained=int((ok&~base).sum()),lost=int((~ok&base).sum()),
                                  interval=np.quantile(boot,[.025,.975]).tolist())
        scores[a] = dict(changes=changes,worst_held_groups=worst,bytes=16 if a=='locate' else 12,
                         passed=d['passed'] and all(ok.sum()>b.sum() for b in originals.values()))
    choices = [key for key in ARMS if scores[key]['passed']]
    choice = min(choices,key=lambda a:(scores[a]['bytes'],-scores[a]['worst_held_groups'])) if choices else None
    return dict(arms=scores,chosen=choice)


def run(cmd,roots,base,e5,source,out,spec):
    configure(672)
    geometry.verify(roots)
    tok = base/'exp_00257/001_corpus'
    train,study = [writer.inputs(roots,s) for s in ('train','study')]
    extra = ptr.new_cases(tok)
    ids = features.distinct([r['x'] for r in (*train.values(),*study.values(),extra)])
    models = get_models(base,e5,source,ids)
    scales = calibrate(models,train[8],ptr.dictionaries(tok,panel.NAMES))
    if cmd=='check':
        out.mkdir(parents=True,exist_ok=False)
        x = study[64]['x'][:2048]
        left,right = panel_scores(models,scales,x,source,'answers64.npz')
        obs = []
        for name,margin in scales.items():
            obs.extend([('weights',name,1,1),('median',name,len(train[8]['x']),min(margin)),
                        ('replay',name,len(x),1)])
        for mode in ARMS:
            combine(x,mode,left,right)
            ties = np.zeros_like(left)
            assert (combine(x,mode,ties,ties)[1]==0).all()
            obs.append(('flat',mode,len(x),1))
        dump(out/'setup.json',dict(medians=scales,weights=DIGESTS))
        return gate(out,spec,obs)
    assert cmd in ('fit','audit')
    assert sha(spec)==json.loads((out/'qualification.json').read_text())['spec_sha256']
    assert scales==json.loads((out/'setup.json').read_text())['medians']
    audit = cmd=='audit'
    if not audit:
        np.savez(out/'new8.npz',**extra)
    scores = {}
    for k,r in [*study.items(),('new',extra)]:
        fname = 'new8.npz' if k=='new' else f'answers{k}.npz'
        scores[id(r['x'])] = panel_scores(models,scales,r['x'],source,fname)
    for mode in ARMS:
        print(cmd,mode)
        folder = out/mode
        if not audit:
            folder.mkdir()
        def predict(_,x):
            wire,at,s,q = combine(x,mode,*scores[id(x)])
            # IDs of the arrays index cached inputs, never features.
            if q is not None:
                key = 'new' if x is extra['x'] else str(x.shape[1])
                path = folder/f'priority{key}.npy'
                if audit:
                    assert np.array_equal(np.load(path),q)
                else:
                    np.save(path,q)
            return wire,at,s
        ptr.evaluate(None,study,extra,tok,folder,audit,predict)
    result = compare(study,out,source)
    print(result)
    if audit:
        from .copy_audit import audit as recount
        assert json.loads((out/'comparison.json').read_text())==result
        recount(roots,out,tok,ARMS)
    else:
        dump(out/'comparison.json',result)


if __name__=='__main__':
    run(sys.argv[1],*map(Path,sys.argv[2:]))

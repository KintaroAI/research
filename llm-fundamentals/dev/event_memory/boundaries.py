"""F674. Explicit failure boundaries for a single record with fixed leaf cuts."""
import json
import numpy as np
import torch

from . import features, fusion, panel, pointer as ptr, stress
from .common import dump


def qualify(base,e5,study,tok):
    rows = stress.build(study,tok)
    lex = ptr.dictionaries(tok,panel.NAMES)
    render = rows['render']
    # Explicit positional control only for auditing the synthetic rendering.
    slots = np.array([(1,6,3),(6,4,0),(4,1,6),(6,1,4)])
    ref = np.take_along_axis(render['x'],slots[render['template']],axis=1)
    assert np.array_equal(ref,ptr.literal(render['y'],lex))
    for i in range(8):
        r = rows[f'cut{i}']
        assert np.array_equal(panel.parse(r['x'][:,24-i:32-i],tok),r['y'])
    for k in (128,256):
        r = rows[f'length{k}']
        assert np.array_equal(panel.parse(r['x'],tok),r['y'])
    for s in ('dual','dual_swap'):
        r = rows[s]
        assert np.array_equal(panel.parse(r['x'][:,24:32],tok),r['y'])
        assert np.array_equal(panel.parse(r['x'][:,40:48],tok),r['y2'])
        # Known signed priorities must select each full clause in turn.
        for i,key in [(3,'y'),(5,'y2')]:
            scores = np.zeros((256,64,3),dtype='f4')
            target = ptr.literal(r[key][:256],lex)
            x = r['x'][:256]
            scores[:,i*8:i*8+8] = x[:,i*8:i*8+8,None]==target[:,None,:]
            wire,ix,_,_ = fusion.combine(x,'bound',scores,scores)
            assert np.array_equal(ptr.unpack(wire)[0],target) and (ix//8==i).all()
    ids = features.distinct([r['x'][:256] for r in rows.values()])
    for name,lookup,_ in features.sources(base,e5,ids,stress.vocabulary(tok)):
        assert torch.isfinite(lookup.vectors).all()
    return [('valid',s,256,1) for s in ('renderings','cuts','collision','depth')]


def positions(x,ids):
    def ordered(a):
        return np.ascontiguousarray(a,dtype='<i2').view('V16').reshape(-1)
    ix = ordered(ids).searchsorted(ordered(x))
    assert np.array_equal(ids[ix],x.reshape(-1,8))
    return ix


def diagnostic(x,v,q,lex,row):
    wire,at,s,_ = fusion.combine(x,'bound',v,q)
    ids,_ = ptr.unpack(wire)
    ans = ptr.labels(ids,lex)
    correct = (ans==row['y']).all(1)
    assert ((at//8)==(at[:,:1]//8)).all()
    result = dict(rows=len(ans),first=int(correct.sum()))
    saved = dict(wire=wire,at=at.astype('u1'),answer=ans)
    if 'y2' in row:
        other = (ans==row['y2']).all(1)
        # A separate top-two diagnostic, storing two entire 12-byte records.
        scores = s.astype('f2').reshape(len(x),-1,8,3)
        strength = scores.max(2).astype('f4').sum(-1)
        best = np.argsort(-strength,axis=1,kind='stable')[:,:2]
        offset = np.take_along_axis(scores.argmax(2),best[:,:,None],axis=1)
        indices = offset+8*best[:,:,None]
        tokens = np.take_along_axis(x,indices.reshape(len(x),6),axis=1).reshape(-1,2,3)
        values = np.take_along_axis(scores.max(2),best[:,:,None],axis=1)
        pair = ptr.pack(tokens,values)
        assert np.array_equal(wire,pair[:,0])
        second = ptr.labels(ptr.unpack(pair[:,1])[0],lex)
        both = (correct & (second==row['y2']).all(1)) | (other & (second==row['y']).all(1))
        result.update(second=int(other.sum()),either=int((correct|other).sum()),
                      both=int((correct&other).sum()),top_two=int(both.sum()),
                      ties=int((strength[:,3]==strength[:,5]).sum()))
        saved.update(top_two=pair)
    if 'template' in row:
        result['by_template'] = [int(correct[row['template']==i].sum()) for i in range(4)]
    return result,saved


def evaluate(base,e5,study,tok,out,fresh,scales,auditing):
    rows = stress.build(study,tok)
    ids = features.distinct([r['x'] for r in rows.values()])
    lex = ptr.dictionaries(tok,panel.NAMES)
    arrays = []
    signatures = {}
    for name,lookup,h in features.sources(base,e5,ids,stress.vocabulary(tok)):
        if name in fresh:
            model = ptr.Pointer(lookup).cuda()
            model.load_state_dict(fresh[name].state_dict())
            s = ptr.infer(model,ids)[2] / np.asarray(scales[name],dtype='f4')
            arrays.append(s)
            signatures[name]=h
    results = {}
    saved = {}
    for tag,row in rows.items():
        x = row['x']
        ix = positions(x,ids)
        features_by_source = [t[ix].reshape(*x.shape,3) for t in arrays]
        r,p = diagnostic(x,*features_by_source,lex,row)
        print(tag,r)
        results[tag]=r
        for name,a in p.items():
            saved[tag+'_'+name] = a
    primary = np.load(out/'fresh/answers64.npz')['writer'][study[64]['pos']==3]
    assert np.array_equal(primary,saved['cut0_answer'])
    results['changed_after_swap'] = int((saved['dual_answer']!=saved['dual_swap_answer']).any(1).sum())
    results['feature_hashes'] = signatures
    if auditing:
        assert json.loads((out/'boundaries.json').read_text())==results
        with np.load(out/'boundaries.npz') as reference:
            assert all(np.array_equal(v,reference[k]) for k,v in saved.items())
    else:
        dump(out/'boundaries.json',results)
        np.savez(out/'boundaries.npz',**saved)

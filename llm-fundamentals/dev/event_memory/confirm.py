"""F674. Confirm a locked two-source reader on independently reserved actor pairs."""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from . import features, fusion, geometry, panel, pointer as ptr, writer
from .common import LENGTHS, configure, dump, gate, sha

SEED = 674
NEW = 'Jake Sophie Nancy Nina Paul Alice Alex Henry David Jenny George Molly'.split()
ARMS = ('original','fresh','local','e5')


def prepare(roots,tok):
    geometry.verify(roots)
    train = writer.inputs(roots,'train')
    study = {k:panel.rows('confirm',k,tok,seed=SEED) for k in LENGTHS}
    extra = ptr.new_cases(tok,NEW)
    assert set(NEW).isdisjoint(ptr.EXTRA+panel.NAMES)
    return train,study,extra


def assignment(train,study,extra,tok,roots):
    existing = set(panel.pairs('train'))|set(panel.pairs('study'))
    held = set(panel.pairs('confirm'))
    assert len(existing)==416 and len(held)==80 and existing.isdisjoint(held)
    obs = [('actors','disjoint',len(held),1)]
    for k,row in study.items():
        assert set(map(tuple,row['pair']))==held
        assert np.array_equal(panel.parse(row['x'],tok),row['y'])
        assert np.array_equal(row['y'][::2,::-1],row['y'][1::2])
        obs.append(('parse',str(k),len(row['x']),1))
    y = study[8]['y']
    obs.append(('roles','permuted',len(y),(y==y[np.arange(len(y))^1]).all(1).mean()))
    return obs


def datasets(train,study,extra,roots):
    # Training and monitoring use the two F668 splits. Confirmation is scored
    # after the last step only. The lexical cache has no learned statistics.
    monitor = writer.inputs(roots,'study')
    ids = features.distinct([r['x'] for r in (*train.values(),*monitor.values(),*study.values(),extra)])
    return monitor,ids


def source_models(base,e5,tok,prior,ids):
    pairs = {}
    for name,lookup,h in features.sources(base,e5,ids,ptr.vocabulary(tok,NEW)):
        if name not in fusion.DIGESTS:
            continue
        path = prior/name/'pointer.pt'
        assert sha(path)==fusion.DIGESTS[name]
        model = ptr.Pointer(lookup).cuda()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        pairs[name] = model.eval().requires_grad_(False)
    return pairs


def pack_status(net):
    return {key:features.digest(model.lookup.vectors) for key,model in net.items()}


def check(roots,base,e5,prior,old,out,spec):
    out.mkdir(parents=True,exist_ok=False)
    cfg = configure(SEED)
    tok = base/'exp_00257/001_corpus'
    lex = ptr.dictionaries(tok,panel.NAMES)
    train,study,extra = prepare(roots,tok)
    obs = assignment(train,study,extra,tok,roots)
    monitor,ids = datasets(train,study,extra,roots)
    models = source_models(base,e5,tok,prior,ids)
    obs.append(('extra','names',len(NEW),1))
    scales = fusion.calibrate(models,train[8],lex)
    assert scales==json.loads((old/'setup.json').read_text())['medians']
    x = monitor[64]['x'][:2048]
    s = fusion.panel_scores(models,scales,x,prior,'answers64.npz')
    wire = fusion.combine(x,'bound',*s)[0]
    expected = np.load(old/'bound/answers64.npz')['wire'][:len(x)]
    assert np.array_equal(wire,expected)
    obs.append(('prior','bound',len(x),1))
    from .boundaries import qualify
    obs.extend(qualify(base,e5,study,tok))
    dump(out/'setup.json',dict(config=cfg,features=pack_status(models),scales=scales))
    gate(out,spec,obs)


def confirm(roots,base,e5,prior,old,out,auditing):
    configure(SEED)
    tok = base/'exp_00257/001_corpus'
    lex = ptr.dictionaries(tok,panel.NAMES)
    train,study,extra = prepare(roots,tok)
    monitor,ids = datasets(train,study,extra,roots)
    original = source_models(base,e5,tok,prior,ids)
    meta = json.loads((out/'setup.json').read_text())
    assert pack_status(original)==meta['features']
    for name,r in [('new8',extra)]+[(f'confirm{k}',r) for k,r in study.items()]:
        path = out/(name+'.npz')
        if auditing:
            with np.load(path) as saved:
                assert all(np.array_equal(v,saved[field]) for field,v in r.items())
        else:
            np.savez(path,**r)
    fresh = {}
    for name,model in original.items():
        print('reload' if auditing else 'fit',name)
        configure(SEED)
        net = ptr.Pointer(model.lookup).cuda()
        folder = out/name
        if auditing:
            net.load_state_dict(torch.load(folder/'pointer.pt',map_location='cpu',weights_only=True))
        else:
            folder.mkdir()
            ptr.fit(net,train,lex,monitor,folder,SEED)
        fresh[name] = net.eval().requires_grad_(False)
    calibrations = {}
    for arm,models in [('original',original),('fresh',fresh),('local',original),('e5',original)]:
        folder = out/arm
        if not auditing:
            folder.mkdir()
        print('evaluate',arm)
        if arm in ('original','fresh'):
            scales = fusion.calibrate(models,train[8],lex)
            if arm=='original':
                assert scales==meta['scales']==json.loads((old/'setup.json').read_text())['medians']
            calibrations[arm] = scales
            def predict(_,x):
                return fusion.combine(x,'bound',*fusion.panel_scores(models,scales,x))[:3]
        else:
            def predict(_,x):
                return ptr.infer(models[arm+'_context'],x)
        ptr.evaluate(None,study,extra,tok,folder,auditing,predict,new_names=NEW)
    decisions = {a:json.loads((out/a/'decision.json').read_text())['writer'] for a in ARMS}
    result = dict(passed=all(decisions[a]['passed'] for a in ('original','fresh')),
                  decisions=decisions,calibration=calibrations)
    if auditing:
        assert json.loads((out/'confirmation.json').read_text())==result
        from .confirm_audit import audit
        audit(roots,out,tok)
    else:
        dump(out/'confirmation.json',result)
    print('primary pass',result['passed'])
    from .boundaries import evaluate
    evaluate(base,e5,study,tok,out,fresh,calibrations['fresh'],auditing)


def run(cmd,roots,base,e5,prior,old,out,spec):
    if cmd=='check':
        return check(roots,base,e5,prior,old,out,spec)
    assert cmd in ('fit','audit')
    assert sha(spec)==json.loads((out/'qualification.json').read_text())['spec_sha256']
    confirm(roots,base,e5,prior,old,out,cmd=='audit')


if __name__=='__main__':
    run(sys.argv[1],*map(Path,sys.argv[2:]))

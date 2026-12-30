"""F274. Preserve the discrete text codec while acquiring the merge and expansion rules."""
import copy
from pathlib import Path
import sys

import numpy as np
import torch

import audit272
from subword_common import (HERE, Step, bind, cosine, digest, fingerprint, load,
                            observations, stream, vector, write)
from subword_categorical import (BATCH, Categorical, fresh as original, objective,
                                  evaluate, train)
from subword_recursion import panel

SPEC = HERE.parent/'tasks/00262-subword-protected.json'


class Protected(Categorical):
    def protect(self):
        self.upper = copy.deepcopy(self.base)
        # Both views use one immutable dictionary and identical request rows.
        self.upper.table = self.base.table
        self.base.requires_grad_(False)
        self.positions.requires_grad_(False)
        return self

    def exchange(self,x,prompt,d):
        h = torch.cat([.32*x,prompt.expand(len(x),-1,-1)],dim=1)
        return self.upper.hidden(h+self.levels[d-1])[:,x.size(1):]


def fresh(f264):
    torch.manual_seed(2721)
    model = Protected()
    state = torch.load(f264/'G4.pt',map_location='cpu',weights_only=True)
    missing,extra = model.load_state_dict(state,strict=False)
    assert set(missing)=={'levels','queries'} and not extra
    model.protect().cuda()
    assert model.upper.table is model.base.table
    return model


def signature(model):
    params = [p.detach().flatten() for p in model.parameters() if not p.requires_grad]
    return fingerprint(torch.cat(params).cpu().numpy())


def verify_leaf(raw,clean):
    for name in ('wire0','pred','loss'):
        actual = raw[name] if name=='wire0' else raw[name][0]
        expected = clean[name] if name=='wire0' else clean[name][0]
        if name=='loss':
            assert np.abs(actual-expected).max()<=1e-5
        else:
            np.testing.assert_array_equal(actual,expected)


def preflight(out,setup,f257,f264,f272):
    ids = panel(f257,'report')
    original_model,model = original(f264),fresh(f264)
    check = evaluate(original_model,ids)
    initial = evaluate(model,ids)
    verify_leaf(initial,check)
    for k in initial:
        np.testing.assert_array_equal(initial[k],check[k])
    source = load(f272/'verified.json')
    for j in range(4):
        assert source['initial'][j]['acc']==np.mean(initial['pred'][j]==ids)
        assert source['initial'][j]['donor']==np.mean(initial['donor'][j]==ids)
    setup.update(anchor=signature(model),initial=fingerprint(initial['wire0']),
                 resident=sum(p.numel() for p in model.parameters()),
                 trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    assert setup['resident']-setup['trainable']==load(f264/'setup.json')['parameters']
    val = panel(f257,'validation')
    assert evaluate(model,val,quick=True)==source['training']['history']['0']
    # Separate eager gradient check on an unrelated copy.
    probe = fresh(f264)
    values = torch.randn(12,2,256,device='cuda',requires_grad=True)
    probe.read(values).square().mean().backward()
    assert values.grad.norm()>0 and all(p.grad is None for p in probe.parameters())
    batch = torch.tensor(val[:BATCH],device='cuda')
    start = vector(model)
    step = Step(model,batch,objective)
    assert torch.equal(start,vector(model))
    assert step.opt.state and all(not v.any() for s in step.opt.state.values() for v in s.values())
    for rate in (0.,.00001):
        y = step(batch,torch.tensor(rate,device='cuda'))
        assert torch.isfinite(y).all() and y[1]>0
        assert torch.equal(start,vector(model))==(rate==0.)
        assert signature(model)==setup['anchor']
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        assert model.levels.grad.norm(dim=1).min()>0 and model.queries.grad.norm(dim=1).min()>0
    n = dict(prior=2,leaf=16384,same=4,freeze=2,wire=4,gradient=3,updates=2)
    setup['observations'] = observations(SPEC,{k:(0,v) for k,v in n.items()})
    print('matched frozen baseline',setup['trainable'],setup['resident'])
    write(out/'setup.json',setup)


def main(mode,out,f257,f264,f272):
    setup = bind(f257,SPEC,['subword_tree','subword_codec','subword_recursion','subword_bits',
                         'subword_rate','subword_categorical','audit272','subword_protected',
                         'audit274','test_subword_protected'])
    assert '3090' in setup['device']
    for key,folder in [('f264',f264),('f272',f272)]:
        prior = load(folder/'verified.json')
        assert prior==load(folder/'scores.json') and prior['setup']==digest(folder/'setup.json')
        meta = load(folder/'setup.json')
        assert meta['f257']==setup['f257']
        for m,h in meta['code'].items():
            assert digest(HERE/(m+'.py'))==h
        setup[key] = digest(folder/'verified.json')
    assert meta['f264']==setup['f264']
    assert digest(f264/'G4.pt')==load(f264/'verified.json')['updates']['G4']['weights']
    train_ids = stream(f257,'train')
    starts = np.random.default_rng(2721).integers(len(train_ids)-63,size=(30000,BATCH))
    rates = cosine(30000,1000,.00015)
    assert fingerprint(starts)==meta['starts']
    common = int(np.bincount(train_ids).argmax())
    assert common==meta['common']
    setup.update(starts=meta['starts'],common=common)
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        return preflight(out,setup,f257,f264,f272)
    known = load(out/'setup.json')
    assert {k:v for k,v in known.items() if k not in
            ('anchor','initial','trainable','resident','observations')}==setup
    model = fresh(f264)
    assert known['anchor']==signature(model)
    ids = panel(f257,'report')
    clean = evaluate(model,ids)
    assert fingerprint(clean['wire0'])==known['initial']
    if mode=='run':
        assert not (out/'terminal.pt').exists()
        rows = torch.tensor(np.asarray(train_ids),device='cuda',dtype=torch.int32).unfold(0,64,1)
        info = train(out,model,rows,starts,rates,panel(f257,'validation'))
        assert known['anchor']==signature(model)
        raw = evaluate(model,ids)
        verify_leaf(raw,clean)
        raw['table'] = model.chunks().detach().cpu().numpy()
        np.savez(out/'results.npz',**raw)
        levels = audit272.measure(raw,common)
        record = dict(setup=digest(out/'setup.json'),levels=levels,training=info,
                      initial=prior['initial'],previous=prior['training']['history'],
                      raw=digest(out/'results.npz'),decision=audit272.decision(levels))
        write(out/'scores.json',record)
    else:
        assert mode=='verify'
        model.load_state_dict(torch.load(out/'terminal.pt',map_location='cpu',weights_only=True))
        assert signature(model)==known['anchor']
        record = load(out/'scores.json')
        prev = dict(np.load(out/'results.npz'))
        check = evaluate(model,ids,prior=prev)
        verify_leaf(check,clean)
        check['table'] = model.chunks().detach().cpu().numpy()
        for k in check:
            if k!='loss':
                np.testing.assert_array_equal(check[k],prev[k])
        worst = float(np.max(np.abs(prev['loss']-check['loss'])))
        assert worst<=1e-5
        write(out/'agreement.json',dict(loss=worst))
        write(out/'verified.json',record)
    print(record['decision'])


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))

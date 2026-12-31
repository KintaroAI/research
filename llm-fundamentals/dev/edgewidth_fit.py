"""F477. Hold the root, paired training and residual fixed. Vary child width and precision."""
import gc
import numpy as np
import torch
from torch import nn

import bitmerge_fit as prior
import envelope_fit as env
import listener_adapter as bridge
from bitmerge_panel import BATCH, STEPS
from subword_common import Step, cosine, digest, load, write
from subword_countwords import store

NEW = ('Bit112','Soft28','Soft112')
DESIGNS = ('Bit28',*NEW,'Direct')
CONDITIONS = ('','Latest','Broken')
FITS = [d+c for d in NEW for c in CONDITIONS]+['DirectLatest','DirectBroken']


class Pair(prior.Encoder):
    def __init__(self,label,leaf):
        design, = [d for d in DESIGNS if label.startswith(d)]
        condition = label[len(design):]
        assert condition in CONDITIONS
        kind = condition or 'Tree'
        super().__init__('Direct' if design=='Direct' else kind,leaf)
        self.kind = kind  # prior.practice passes broken=True only for its training objective
        self.design = design
        self.label = label
        self.wide = design.endswith('112')
        self.soft = design.startswith('Soft')
        self.width = 112 if self.wide else 28
        if self.wide:
            torch.manual_seed(4775)
            self.expand = nn.Linear(512,84)
            self.columns = nn.Linear(168,512,bias=False)
            nn.init.zeros_(self.columns.weight)

    def leaf_codes(self,x):
        assert x.shape[1:]==(2,6,256) and self.design!='Direct'
        def project(part):
            first,act,norm,linear = self.message.writer
            hidden = norm(act(first(env.normalized(part))))
            values = linear(hidden)
            if self.wide:
                values = torch.cat((values,self.expand(hidden)),1)
            code = values.float().tanh()
            return code.half() if self.soft else env.sign(code)
        return torch.stack([project(v) for v in x.unbind(1)],1)

    def merge(self,children):
        assert children.shape[1:]==(2,self.width)
        left,right = children.float().unbind(1)
        if self.kind=='Latest':
            left = right
        first,act,norm,last = self.parent
        h = first(torch.cat((left[:,:28],right[:,:28]),1))
        if self.wide:
            h = h+self.columns(torch.cat((left[:,28:],right[:,28:]),1))
        skip = right[:,:28]
        if self.soft:
            skip = env.sign(skip)
        z = last(norm(act(h))).float()+.25*skip
        return env.sign(z.tanh())

    def emit(self,x,broken=False):
        assert x.shape[1:]==(2,6,256)
        direct = self.design=='Direct'
        y = x if direct else self.leaf_codes(x)
        if broken:
            assert self.kind=='Broken'
            y = torch.stack((y[:,0].roll(len(y)//2,0),y[:,1]),1)
        if direct:
            if self.kind=='Latest':
                y = torch.stack((y[:,1],y[:,1]),1)
            return self.direct(y)
        return self.merge(y)


def fresh(label,leaf):
    torch.manual_seed(4695)
    return Pair(label,leaf).cuda().train()


def step_check(layer,lm,bank,target):
    idx = torch.arange(BATCH,device='cuda')
    initial = bridge.state(layer)
    step = Step(layer,idx,prior.objective(lm,bank,target))
    assert bridge.state(layer)==initial
    loss = step(idx,torch.tensor(.0005,device='cuda'))
    assert torch.isfinite(loss).all() and loss[1]>0 and bridge.state(layer)!=initial
    # Check disconnected inputs after moving away from the identity.
    y = bank[:BATCH].float().requires_grad_()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        code = layer.emit(y)
    assert (code.abs()==1).all()
    grad, = torch.autograd.grad(code.sum(),y)
    assert torch.isfinite(grad).all() and grad[:,1].abs().sum()>0
    assert bool(grad[:,0].abs().sum()==0)==(layer.kind=='Latest')
    if layer.kind=='Broken':
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            moved = torch.stack((y[:,0].roll(BATCH//2,0),y[:,1]),1)
            assert torch.equal(layer.emit(y,True),layer.emit(moved))


def fit(label,leaf,lm,host,answers,pilot,targets,out,verify):
    model = fresh(label,leaf)
    rates = torch.tensor(cosine(STEPS,256,.0005),device='cuda')
    info,path,log = (out/(label+v) for v in ('.json','.pt','.npz'))
    assert all(v.requires_grad for v in model.parameters())
    meta = dict(initial=bridge.state(model),setup=digest(out/'setup.json'),
                params=sum(p.numel() for p in model.parameters()))
    if verify:
        data = load(info)
        assert all(data[k]==v for k,v in meta.items())
        assert digest(path)==data['weights'] and digest(log)==data['log']
        model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        with np.load(log) as z:
            np.testing.assert_array_equal(z['rates'],rates.cpu().numpy())
            assert np.isfinite(z['trace']).all() and z['trace'].shape==(STEPS,2)
    else:
        print('Fitting',label)
        assert not path.exists()
        tests,trace,seconds = prior.practice(out,model,lm,host,answers,pilot,targets,rates)
        gc.collect()
        model.zero_grad(set_to_none=True)
        torch.save(model.state_dict(),path)
        h = store(out,label,dict(trace=trace.cpu().numpy(),rates=rates.cpu().numpy()),False)[0]
        data = dict(**meta,weights=digest(path),log=h,final=bridge.state(model),
                    pilots=tests,seconds=seconds)
        write(info,data)
    model.eval().requires_grad_(False)
    assert bridge.state(leaf.writer)!=bridge.state(model.message.writer)
    assert meta['initial']!=bridge.state(model)==data['final']
    assert prior.inspect(model,lm,pilot,targets)==data['pilots'][str(STEPS)]
    assert all(v['saving']>=.02 for v in data['pilots'].values())
    if model.wide:
        assert model.columns.weight.abs().sum()>0
    return model,data

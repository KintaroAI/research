"""F507. Serialize children first, then vary only the supplied root counts."""
from functools import partial

import torch

import edgemix_io as wire
from bitmerge_io import messages
from edgecount_fit import CODES,NAMES,Three
from edgelevel_io import change
from edgepractice_io import references


def root(panel,model,tag,pair,orientation,log):
    label = model.label+tag
    actual = tuple(1+i for i in CODES[orientation])
    log[panel.name+label] = list(actual)
    code = messages(partial(model.terminal,code=orientation),pair)
    panel.root(label,model,code)
    return code


def full(panel,model,log):
    for tag in (('','FirstSwap','PairSwap') if model.label=='Tree' else ('',)):
        v = change(panel.edges,tag) if tag else panel.edges
        if tag=='PairSwap':
            nodes = base.clone()
            nodes[:,0] = nodes[:,0].roll(len(nodes)//2,0)
        else:
            nodes = panel.branches(model,v,tag)
            if not tag:
                base = nodes
        code = root(panel,model,tag,nodes,'Deep',log)
        assert torch.equal(code,messages(model.emit,v))
    if model.label=='Tree':
        # Same within-pair order check as F501.
        v = change(panel.edges,'Reverse')
        nodes = panel.branches(model,v,'Reverse')
        code = root(panel,model,'Reverse',nodes,'Deep',log)
        assert torch.equal(code,messages(model.emit,v))


def triple(panel,model,log):
    def transmit(tag,x,y):
        key = panel.name+model.label+tag
        v = messages(model.values,torch.stack((x,y),1)).half()
        value,panel.files[key] = wire.send(panel.out/(key+'.bin'),v,panel.verify)
        return value

    b,c,d = panel.edges[:,1:].unbind(1)
    if model.label=='TreeLatest':
        b = c
    right = transmit('CD',c,d)
    for swap in (('','Swap') if model.label=='Tree' else ('',)):
        first = b.roll(len(b)//2,0) if swap else b
        left = transmit('BC'+swap,first,c)
        for shape,pair in [('Left',(left,d)),('Right',(first,right))]:
            pair = torch.stack(pair,1)
            changes = [(swap,shape)]
            if not swap and model.label=='Tree':
                changes += [('Flip','Right' if shape=='Left' else 'Left'),('Erase','Short')]
            for suffix,orientation in changes:
                code = root(panel,model,shape+suffix,pair,orientation,log)
                if not swap:
                    layer = Three(model,shape,orientation)
                    assert torch.equal(code,messages(layer.emit,panel.edges))


@torch.no_grad()
def arm(panels,name,model,log):
    assert name in NAMES
    for k,panel in panels.items():
        side = wire.Panel(panel.out,k+name,panel.rows,panel.edges,panel.lm,panel.files,
                          panel.saved,panel.verify)
        if k!='fresh':
            full(side,model,log)
        root(side,model,'Short',side.edges[:,2:],'Short',log)
        triple(side,model,log)
        assert not set(name+j for j in side.cost)&set(panel.cost)
        panel.cost.update({name+j:v for j,v in side.cost.items()})

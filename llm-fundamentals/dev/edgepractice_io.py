"""F501. Two, three and four leaves with the same terminal reader."""
import numpy as np
import torch

import edgefill_io as old
import edgemix_io as wire
from bitmerge_io import messages
from edgepractice_fit import Three,NAMES


@torch.no_grad()
def references(folder,name,rows,edges,models,writer,source,files,saved,verify,actors,prior):
    if name=='fresh':
        edges = old.records(folder,name,rows,models,writer,source,files,verify)
        for label in 'BCD':
            key = name+'Leaf'+label
            assert files[key]==prior['files'][key]
    panel = wire.Panel(folder,name,rows,edges,models['B'],files,saved,verify)
    old.original(panel,actors)
    # Only F491 Quarter is the matched schedule in F501.
    wanted = {'Short','Raw158','Raw110','RawBSwap','QuarterTreeShort',
              'QuarterTreeLeft','QuarterTreeRight','QuarterTreeLeftSwap','QuarterTreeRightSwap'}
    assert set(panel.cost)==wanted
    for key in wanted:
        assert files[name+key]==prior['files'][name+key]
        assert saved[name+key]==prior['raw'][name+key]
    for segment in ('BC','CD','BCSwap'):
        key = name+'QuarterTree'+segment
        assert files[key]==prior['files'][key]
    return panel


def control(panel,layer):
    """Apply a C-for-B substitution only in the matched Latest control."""
    label = layer.label
    assert label in ('TreeLatest','TreeBroken')
    b,c,d = panel.edges[:,1:].unbind(1)
    if label=='TreeLatest':
        b = c
    def transmit(segment,x,y):
        key = panel.name+label+segment
        value = messages(layer.values,torch.stack((x,y),1)).half()
        node,panel.files[key] = wire.send(panel.out/(key+'.bin'),value,panel.verify)
        return node
    for side,parts in [('Left',(transmit('BC',b,c),d)),('Right',(b,transmit('CD',c,d)))]:
        code = messages(layer.terminal,torch.stack(parts,1))
        assert torch.equal(code,messages(Three(layer,side).emit,panel.edges))
        panel.root(label+side,layer,code)


@torch.no_grad()
def arm(panels,name,model):
    for k,panel in panels.items():
        side = wire.Panel(panel.out,k+name,panel.rows,panel.edges,panel.lm,panel.files,
                          panel.saved,panel.verify)
        if k!='fresh':
            side.evaluate(model)
        else:
            side.root(model.label+'Short',model,messages(model.terminal,side.edges[:,2:]))
        if model.label=='Tree':
            wire.trio(side,'Tree',model)
            for grouping in NAMES:
                code = messages(Three(model,grouping).emit,side.edges)
                payload = side.out/(side.name+'Tree'+grouping+'.bin')
                bits = np.unpackbits(np.fromfile(payload,'u1').reshape(len(code),28),axis=1)
                np.testing.assert_array_equal(bits[:,:28],(code>0).cpu().numpy())
        else:
            control(side,model)
        assert not set(name+j for j in side.cost)&set(panel.cost)
        panel.cost.update({name+j:v for j,v in side.cost.items()})

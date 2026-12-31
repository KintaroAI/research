"""F497. Reuse one of three paid Q4 records with no information from leaf A."""
import numpy as np
import torch

from bitmerge_io import messages,raw
from edgelevel_fit import raw_edges
from edgemix_io import Panel,intervene,raw_swap,send,trio
from edgefill_score import TREES
from subword_common import fingerprint

ORDER = {'DoubleB':(0,0,1,2),'DoubleC':(0,1,1,2),'DoubleD':(0,1,2,2)}


def duplicate(trio,kind):
    assert trio.shape[1:]==(3,28)
    return trio[:,ORDER[kind]]


def inputs(rows):
    """Preserve batch geometry without exposing the first leaf to the writer."""
    assert rows.shape[1]==214
    return np.column_stack((rows[:,48:96],rows[:,48:192]))


def records(folder,name,rows,models,writer,source,files,verify):
    bb,cd = raw_edges(inputs(rows),models,writer,source)
    assert torch.equal(bb[:,0],bb[:,1])
    leaves = []
    for letter,v in zip('BCD',(bb[:,0],cd[:,0],cd[:,1]),strict=True):
        key = name+'Leaf'+letter
        restored,files[key] = send(folder/(key+'.bin'),v,verify)
        leaves.append(restored)
    # F491's trio implementation indexes the last three leaves.
    # The inert first slot keeps its shape compatible.
    return torch.stack((torch.zeros_like(leaves[0]),*leaves),1)


def original(panel,actors):
    for label,n in [('Raw110',110),('Raw158',158)]:
        values = panel.rows[:,206-n:206].copy()
        panel.record(label,raw(panel.out,panel.name+label,values,panel.lm,panel.target,
                               panel.verify,panel.files))
    raw_swap(panel)
    for name,layer in actors.items():
        short = name+'Short' if name!='Short' else 'Short'
        panel.root(short,layer,messages(layer.terminal,panel.edges[:,2:]))
        if name in TREES:
            trio(panel,name,layer)


def check_original(panel,prior,recent):
    k = panel.name
    for label in panel.cost:
        record = prior if label in ('Short','Raw158','Raw110') else recent
        assert panel.files[k+label]==record['files'][k+label]
        assert panel.saved[k+label]==record['raw'][k+label]
    for name in TREES:
        for segment in ('BC','CD','BCSwap'):
            key = k+name+segment
            assert panel.files[key]==recent['files'][key]


def complete(panel,actors,routes):
    leaves = panel.edges[:,1:]
    for label in TREES:
        layer = actors[label]
        for suffix,sources in [('',leaves),('Swap',intervene(leaves))]:
            for kind in ORDER:
                key = label+kind+suffix
                arranged = duplicate(sources,kind)
                routes[panel.name+key] = fingerprint(arranged.cpu().numpy())
                children = []
                for side,block in zip(('Older','Newer'),arranged.split(2,dim=1),strict=True):
                    name = panel.name+key+side
                    summary = messages(layer.values,block).half()
                    path = panel.out/(name+'.bin')
                    value,panel.files[name] = send(path,summary,panel.verify)
                    children.append(value)
                code = messages(layer.terminal,torch.stack(children,1))
                # Check the read-back path against the original balanced computation.
                assert torch.equal(code,messages(layer.emit,arranged))
                panel.root(key,layer,code)


@torch.no_grad()
def challenge(out,rows,models,writer,source,actors):
    assert rows.shape==(512,214)
    changed = rows.copy()
    changed[:,:48] = (changed[:,:48]+1)%10000
    changed[:,206:] = (changed[:,206:]+1)%10000
    assert np.array_equal(inputs(rows),inputs(changed))
    files,saved = {},{}
    a = records(out,'pilot',rows,models,writer,source,files,False)
    b,c = raw_edges(changed[:,:192],models,writer,source)
    from edgelevel_fit import quantize
    assert torch.equal(quantize(torch.cat((b[:,1:],c),1)),a[:,1:])
    panel = Panel(out,'pilot',rows,a,models['B'],files,saved,False)
    complete(panel,actors,{})
    assert len(panel.cost)==12
    assert all(files['pilot'+k]['stride']==28 for k in panel.cost)

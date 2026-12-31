"""F487. Four serialized Q4 leaves, two serialized Q4 branches, one hard packet."""
import numpy as np
import torch

import bitmerge_io as io
import edgepack_wire as wire
import edgelevel_fit as fit
from envelope_io import numbers
from subword_countwords import store

FULL = ('Tree','Direct','Frozen')


def change(x,how):
    assert x.shape[1:]==(4,28)
    altered = x.clone()
    if how=='PairSwap':
        altered[:,:2] = x[:,:2].roll(len(x)//2,0)
    elif how=='FirstSwap':
        altered[:,0] = x[:,0].roll(len(x)//2,0)
        assert torch.equal(x[:,1],altered[:,1])
    else:
        assert how=='Reverse'
        altered[:,:2] = x[:,:2].flip(1)
    assert torch.equal(altered[:,2:],x[:,2:])
    return altered


def leaves(out,name,rows,models,writer,source,verify,files):
    pairs = fit.raw_edges(rows[:,:192],models,writer,source)
    edges = []
    for side,raw in zip(('Older','Newer'),pairs,strict=True):
        v = wire.edge(out,name+side,raw,'Q4',verify,files)
        assert torch.equal(v,fit.quantize(raw))
        edges.append(v)
    return torch.cat(edges,1)


class Panel:
    def __init__(self,out,name,rows,edges,lm,files,saved,verify):
        self.out,self.name,self.rows,self.edges = out,name,rows,edges
        self.files,self.saved,self.verify = files,saved,verify
        self.lm,self.target = lm,numbers(rows[:,206:])
        self.cost = {}

    def record(self,label,pair):
        key = self.name+label
        rec,self.cost[label] = pair
        self.saved[key] = store(self.out,key,rec,self.verify)[0]
        return rec

    def root(self,label,model,code):
        return self.record(label,io.root(self.out,self.name+label,model.message,self.lm,
                                         self.rows[:,144:206],self.target,code,self.verify,self.files))

    def originals(self):
        for label,n in [('Raw16',16),('Raw110',110),('Raw158',158),('Raw206',206),
                        ('RawPairSwap',206),('RawFirstSwap',206)]:
            text = self.rows[:,206-n:206].copy()
            if label.endswith('Swap'):
                length = 48 if label=='RawFirstSwap' else 96
                text[:,:length] = np.roll(text[:,:length],len(text)//2,axis=0)
            self.record(label,io.raw(self.out,self.name+label,text,self.lm,self.target,
                                     self.verify,self.files))

    def replay(self,model,prior,report):
        key = self.name+'Q4'
        short = io.messages(model.terminal,self.edges[:,2:])
        rec = self.root('FrozenShort',model,short)
        assert self.files[self.name+'Newer']['sha']==report['files'][key+'Children']['sha']
        assert self.files[self.name+'FrozenShort']['sha']==report['files'][key]['sha']
        assert store(prior,key,rec,True)[0]==report['raw'][key]

    def branches(self,model,signals,suffix):
        right = signals[:,2:]
        left = right if model.label.endswith('Latest') else signals[:,:2]
        outputs = torch.stack([io.messages(model.values,p).half() for p in (left,right)],1)
        key = self.name+model.label+suffix+'Branches'
        pair = wire.edge(self.out,key,outputs,'Q4',self.verify,self.files)
        assert torch.equal(pair,fit.quantize(outputs))
        return pair

    def evaluate(self,model):
        label = model.label
        if label=='Short':
            self.root(label,model,io.messages(model.emit,self.edges))
            return
        if label!='Frozen':
            self.root(label+'Short',model,io.messages(model.terminal,self.edges[:,2:]))
        for intervention in (('','PairSwap','FirstSwap','Reverse') if label in FULL else ('',)):
            signals = change(self.edges,intervention) if intervention else self.edges
            if model.direct:
                code = io.messages(model.emit,signals)
            else:
                if intervention=='PairSwap':
                    pair = io.swap(unaltered,'Swap')
                else:
                    pair = self.branches(model,signals,intervention)
                    if not intervention:
                        unaltered = pair
                    else:
                        assert torch.equal(pair[:,1],unaltered[:,1])
                code = io.messages(model.terminal,pair)
                assert torch.equal(code,io.messages(model.emit,signals))
            self.root(label+intervention,model,code)

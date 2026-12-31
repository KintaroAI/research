"""F484. What is the shortest frozen child code still useful for predicting unseen text?"""
from pathlib import Path
import sys
import numpy as np
import torch

import bitmerge_fit as training
import bitmerge_io as io
import bitmerge_score as groups
import edgewidth_fit as fit
import edgewidth_io as wire
import edgepack_score as score
import edgepack_wire as pack
import envelope_io as fields
import listener_adapter as bridge
import subword_bitmerge as base
import subword_edgewidth as prior
from subword_common import HERE,bind,digest,load,observations,write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00472-subword-edgepack.json'
MODULES = prior.MODULES+['edgepack_panel','edgepack_wire','edgepack_score',
                         'subword_edgepack','test_subword_edgepack','audit484']
REFERENCES = ('Soft28','Soft28Latest','Soft28Broken','Direct','DirectLatest','DirectBroken','Bit112')


def inputs(out,root):
    cfg,models,writer,leaf,book,cases,tags,_,_,(path,s) = prior.sources(root)
    old = root/'exp_00477/001_edgewidth'
    archive = load(old/'verified.json')
    assert archive==load(old/'scores.json') and archive['setup']==digest(old/'setup.json')
    assert all(load(old/'setup.json')[k]==v for k,v in cfg.items())
    assert archive['approach']['Soft28']==archive['utility']['Direct']=='success'
    registry = {}
    for label in REFERENCES:
        actor = fit.fresh(label,leaf)
        folder,record = (path,s) if label=='Direct' else (old,archive)
        h = record['training'][label]
        fn = folder/(label+'.pt')
        assert digest(fn)==h['weights'] and bridge.state(actor)==h['initial']
        actor.load_state_dict(torch.load(fn,map_location='cpu',weights_only=True))
        assert bridge.state(actor)==h['final']
        registry[label] = actor.eval().requires_grad_(False)
    corpus = root/'exp_00257/001_corpus'
    info = bind(corpus,SPEC,MODULES)
    fresh = load(out/'source.json')
    assert fresh['packet']==digest(out/'selection.npz') and 'data01.json' not in fresh['sources']
    with np.load(out/'selection.npz') as z:
        cases['novel'] = z['novel']
        assert z['hits'].shape==(9216,5) and (~z['hits'].any(1)).sum()>=8192
    assert cases['novel'].shape==(8192,214)
    letters = np.array([any(65<=n<=90 or 97<=n<=122 for n in bytes.fromhex(h))
                        for h in load(corpus/'pieces.json')])
    freq = np.array(load(corpus/'verified.json')['splits']['train']['frequencies'])
    info.update(f477=digest(old/'verified.json'),f469=cfg['f469'],fresh=digest(out/'source.json'),
                checkpoints={k:bridge.state(m) for k,m in registry.items()},
                **{k:cfg[k] for k in ('models','leaf','writer')})
    labels = {k:a['2'] for k,a in tags.items()}
    labels['novel'] = groups.groups(cases['novel'],letters,freq,'2')
    return (info,models,writer,leaf,registry,cases,labels,book,((path,s),(old,archive)))


def frozen(info,models,writer,leaf,registry):
    base.frozen(models,writer,leaf,info)
    for label,actor in registry.items():
        assert bridge.state(actor)==info['checkpoints'][label]
        assert all(not z.requires_grad and z.grad is None for z in actor.parameters())


class Panel:
    def __init__(self,out,name,rows,bank,reader,archive,files,saved,verify):
        self.out,self.panel,self.rows,self.bank = out,name,rows,bank
        self.lm,self.archive,self.verify = reader,archive,verify
        self.files,self.saved = files,saved
        self.target = fields.numbers(rows[:,206:])
        self.cost,self.code,self.signals = {},{},{}

    def check(self,label,original,rec=None):
        if self.panel=='novel':
            return
        a,b = self.archive
        folder,report = b if original.startswith(('Bit112','Soft28','DirectLatest','DirectBroken')) else a
        old = self.panel+original
        key = self.panel+label
        assert self.files[key]['sha']==report['files'][old]['sha'],(key,old)
        if rec is not None:
            assert store(folder,old,rec,True)[0]==report['raw'][old]

    def record(self,label,pair,old=None):
        key = self.panel+label
        rec,self.cost[label] = pair
        self.saved[key] = store(self.out,key,rec,self.verify)[0]
        if old:
            self.check(label,old,rec)

    def forecast(self,label,model,code,old=None):
        self.code[label] = code
        self.record(label,io.root(self.out,self.panel+label,model,self.lm,self.rows[:,144:206],
                                  self.target,code,self.verify,self.files),old)

    def literals(self,book,leaf):
        history = self.rows[:,:206]
        for label,size in [('Raw16',16),('Raw62',62),('Raw110',110),('RawSwap2',110)]:
            ids = history[:,-size:].copy()
            if label=='RawSwap2':
                ids[:,:48] = np.roll(ids[:,:48],len(ids)//2,axis=0)
                np.testing.assert_array_equal(ids[:,48:],history[:,-62:])
            self.record(label,io.raw(self.out,self.panel+label,ids,self.lm,self.target,
                                     self.verify,self.files),label)
        self.record('Huffman',io.huffman(self.out,self.panel+'Huffman',history[:,-62:],book,self.lm,
                                         self.target,self.verify,self.files),'Huffman')
        self.forecast('Original',leaf,io.messages(leaf.emit,self.bank[:,1]),'Original')

    def displaced(self,layer,signals,direct=False):
        altered = io.swap(signals,'Swap')
        assert torch.equal(io.swap(altered,'Swap'),signals)
        return io.messages(layer.emit if direct else layer.merge,altered)

    def full(self,registry):
        for label,layer in registry.items():
            if label.startswith('Direct'):
                original = 'Direct2' if label=='Direct' else label
                code = io.messages(layer.emit,self.bank)
                self.forecast(label,layer.message,code,original)
                if label=='Direct':
                    self.forecast(label+'Swap',layer.message,self.displaced(layer,self.bank,True),original+'Swap')
                continue
            pair = wire.edge(self.out,self.panel+label,layer,io.messages(layer.leaf_codes,self.bank),
                             self.verify,self.files)
            self.check(label+'Children',label+'Children')
            self.forecast(label,layer.message,io.messages(layer.merge,pair),label)
            if layer.soft:
                self.signals[label] = pair
                if label=='Soft28':
                    self.forecast('Soft28Swap',layer.message,self.displaced(layer,pair),'Soft28Swap')
                code = io.messages(layer.merge,torch.where(pair>=0,1.,-1.))
                self.forecast(label+'Signs',layer.message,code,label+'Signs')

    def rounded(self,registry):
        changes = {}
        for tag in score.LABELS:
            for condition in fit.CONDITIONS:
                label = tag+condition
                source = 'Soft28'+condition
                layer = registry[source]
                pair = pack.edge(self.out,self.panel+label+'Children',self.signals[source],tag,self.verify,self.files)
                code = io.messages(layer.merge,pair)
                self.forecast(label,layer.message,code)
                changes[label] = float((code!=self.code[source]).sum(1).float().mean())
                if tag=='Signs':
                    assert torch.equal(code,self.code[source+'Signs'])
                    np.testing.assert_array_equal(self.cost[label],self.cost[source+'Signs'])
                if not condition:
                    self.forecast(label+'Swap',layer.message,self.displaced(layer,pair))
        return changes


@torch.no_grad()
def main(mode,out,root):
    torch.cuda.set_per_process_memory_fraction(.52)
    cfg,models,writer,leaf,registry,cases,tags,book,archive = inputs(out,root)
    score.checks()
    setup = out/'setup.json'
    directory = out/'probe' if mode=='preflight' else out
    directory.mkdir(exist_ok=True)
    verify = mode=='verify'
    if mode!='preflight':
        initial = load(setup)
        assert all(initial[k]==v for k,v in cfg.items())
    files,saved,panels = {},{},{}
    controls = cfg['controls'] = {}
    for name,rows in cases.items():
        bank = training.features(rows[:,:192],models,writer)[:,2:]
        panel = panels[name] = Panel(directory,name,rows,bank,models['B'],archive,files,saved,verify)
        panel.literals(book,leaf)
        panel.full(registry)
        controls[name] = score.qualify(panel.cost,tags[name])
        print(name,'passed raw and matched controls',controls[name]['old'],controls[name]['new'])
    frozen(cfg,models,writer,leaf,registry)
    if mode=='preflight':
        for tag in score.LABELS:
            x = panels['base'].signals['Soft28'][:256]
            decoded = pack.edge(directory,tag+'Test',x,tag,False,{})
            assert torch.equal(decoded>=0,x>=0)
            if tag=='Signs':
                code = io.messages(registry['Soft28'].merge,decoded)
                assert torch.equal(code,panels['base'].code['Soft28Signs'][:256])
        n = sum(item['old'] for item in controls.values())
        counts = dict(stories=24576,screened=9216,old=n,replay=16384,utility=6,raw=3,
                      bytes=len(score.LABELS),causal=256,decisions=3)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
        print('All prerequisites passed')
        return write(setup,cfg)
    assert initial['controls']==controls
    changes,reports = {},{}
    for name,panel in panels.items():
        changes[name] = panel.rounded(registry)
        reports[name] = score.assess(panel.cost,tags[name])
        print(name,'widths',reports[name]['passes'])
    frozen(cfg,models,writer,leaf,registry)
    totals = score.combine(reports)
    result = dict(setup=digest(setup),files=files,raw=saved,reports=reports,changes=changes,**totals)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(totals)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))

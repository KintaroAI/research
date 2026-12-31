"""F466. Test fixed 28-bit packets in new stories and exact keyword pairs."""
from pathlib import Path
import sys

import numpy as np
import torch

import envelope_fit as fit
import envelope_io as io
import envelope_score as old
import envelope_wire as wire
import keypairs_score as score
import listener_adapter as bridge
import subword_chain as chain
import subword_envelope as prev
from subword_common import HERE, bind, digest, load, observations, write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00454-subword-keypairs.json'
MODULES = prev.MODULES+['subword_keypairs','keypairs_panel','keypairs_score','test_subword_keypairs',
                        'audit466','suffix_panel','resume_panel','story_corpus','subword_recheck',
                        'recall_panel','recheck_archive']
eq = np.testing.assert_array_equal


def sources(out,root):
    before,p,models,senders,_,panels,_ = chain.sources(root)
    corpus = root/'exp_00257/001_corpus'
    cfg = bind(corpus,SPEC,MODULES)
    q = root/'exp_00463/001_envelope'
    initial = load(q/'setup.json')
    s = load(q/'verified.json')
    assert s==load(q/'scores.json') and s['setup']==digest(q/'setup.json')
    assert s['decision']==s['learned']=='success'
    assert before['models']==initial['models'] and before['f440']==initial['f440']
    assert all(cfg['code'][k]==h for k,h in initial['code'].items())
    assert initial['writer']==bridge.state(senders['Joint'])
    assert initial['packet']==digest(q/'inputs.npz')
    for k,h in initial['tables'].items():
        assert h==digest(q/(k+'.bin'))
    frequency = np.fromfile(q/'frequency.bin',dtype='<i4')
    book = (q/'lengths.bin').read_bytes()
    assert frequency.size==len(book)==10000
    for k,data in s['records'].items():
        assert data['sha']==digest(q/(k+'.bin')) and s['raw'][k]==digest(q/(k+'.npz'))
    readers = {}
    for k,t in s['training'].items():
        path = q/(k+'.pt')
        assert digest(path)==t['weights']
        model = fit.fresh(k,models['B'])
        model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
        assert t['final']==bridge.state(model)
        readers[k] = model.eval().requires_grad_(False)
    scale = load(p/'AJoint.json')['rms_or_scale']
    assert float(np.float32(scale))==scale==senders['Joint'].scale
    source = load(out/'source.json')
    assert digest(out/'selection.npz')==source['file']
    with np.load(out/'selection.npz') as z:
        rows = z['rows']
        assert rows.shape==(12288,86) and not (z['first']|z['last'])[z['positions']].any()
    datasets = dict(ordinary=rows[:8192],matched=rows[8192:])
    alpha = np.array([any(65<=i<=90 or 97<=i<=122 for i in bytes.fromhex(v))
                      for v in load(corpus/'pieces.json')])
    masks = {k:old.groups(v,alpha,frequency) for k,v in datasets.items()}
    for k,m in masks.items():
        assert m['early'].sum()>=(500 if k=='ordinary' else 150) and m['new'].sum()>=10000
    cfg.update(f463=digest(q/'verified.json'),models=before['models'],writer=initial['writer'],
               scale=scale,source=digest(out/'source.json'),fixed=initial['fixed'],
               receivers={k:v['final'] for k,v in s['training'].items()})
    return (cfg,models,senders['Joint'],readers,frequency,book,datasets,masks,
            (q,s,panels['base'][:,2:].copy()))


def check_keys(rows,freq):
    x = rows[:,:62]
    n = len(x)
    assert n%2==0
    keys = wire.keywords(x[:,:48],freq)
    other = np.roll(keys,n//2,axis=0)
    eq(keys,other)
    assert len(np.unique(keys,axis=0))==n//2
    for kind in ('Rare','RareLiteral'):
        out = wire.emit(kind,x,keys)
        assert out==wire.emit(kind,x,other)
        io.check_packet(kind,out,x,keys)
    return n


def replay(root,q,s,rows,models,writer,readers,freq,book):
    name = 'base'
    records = {}
    def same(label,rec,cost):
        assert store(q,name+label,rec,True)[0]==s['raw'][name+label]
        assert cost[:,:8].mean()==s['reports'][name]['summary'][label]['bits']
    prev.fixed(q,name,models['B'],rows,book,freq,root/'exp_00449/001_chain',True,same,records)
    for k in fit.METHODS:
        bank = prev.inputs(k,rows,models,writer,freq)
        prev.learned(q,name,k,models['B'],readers[k],rows,bank,True,same,records)
    assert len(records)==16 and records=={k:v for k,v in s['records'].items() if k.startswith(name)}
    print('All 16 original packet files and forecasts identical')


def totals(cfg,records,s):
    reference = {alias+key[len(panel):]:entry
                 for panel,alias in [('ordinary','base'),('matched','other')]
                 for key,entry in records.items() if key.startswith(panel)}
    assert len(reference)==32
    cost = prev.storage(cfg,reference,s['training'])
    assert cost==s['storage']
    for k,z in cost.items():
        c = 4 if k in ('JointBit','Random','Soft') else 0
        z['calibration'] = c
        z['bytes'] += c
        z['including_B'] += c
    return cost


def check_frozen(cfg,models,writer,readers):
    chain.prior.immutable(models,cfg)
    assert bridge.state(writer)==cfg['writer']
    assert all(bridge.state(m)==cfg['receivers'][k] for k,m in readers.items())
    assert all(not p.requires_grad and p.grad is None for m in (writer,*readers.values()) for p in m.parameters())


@torch.no_grad()
def main(mode,out,root):
    torch.cuda.set_per_process_memory_fraction(.24)
    cfg,models,writer,readers,freq,book,panels,masks,previous = sources(out,root)
    preflight,verify = mode=='preflight',mode=='verify'
    setup = out/'setup.json'
    if not preflight:
        planned = load(setup)
        assert all(planned[k]==v for k,v in cfg.items())
    score.checks()
    assert check_keys(panels['matched'],freq)==4096
    if preflight:
        replay(root,*previous,models,writer,readers,freq,book)
    prices,raw,records,observed = {},{},{},{}
    refs = out/'direct'
    refs.mkdir(exist_ok=True)
    lm = models['B']
    for name,rows in panels.items():
        prices[name] = {}
        def save(label,rec,cost):
            prices[name][label] = cost
            if not preflight:
                raw[name+label] = store(out,name+label,rec,verify)[0]
        reference = chain.query(lm,lm.table(io.numbers(rows[:,46:62])),io.numbers(rows[:,62:]))[0]
        store(refs,name+'Raw16',reference,not preflight)
        prev.fixed(out,name,lm,rows,book,freq,refs,not preflight,save,records)
        tags = masks[name]
        tests = score.control(prices[name],tags)
        if name=='matched':
            assert score.decision(tests,dict(context=.02))=='success',tests
        observed[name] = dict(raw=tests,early=int(tags['early'].sum()),new=int(tags['new'].sum()))
        print(name,'qualified',observed[name])
        if not preflight:
            assert observed[name]==planned['qualified'][name]
            for k in fit.METHODS:
                bank = prev.inputs(k,rows,models,writer,freq)
                prev.learned(out,name,k,lm,readers[k],rows,bank,verify,save,records)
            assert (out/(name+'Rare.bin')).read_bytes()==(out/(name+'RareLiteral.bin')).read_bytes()
    check_frozen(cfg,models,writer,readers)
    if preflight:
        cfg['qualified'] = observed
        counts = dict(stories=12288,ordinary=8192,paired=2048,
                      early=sum(z['early'] for z in observed.values()),new=sum(z['new'] for z in observed.values()),
                      replay=16,raw=2,invariant=4096,accounting=12288,causal=256,decisions=3)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
        print('All prerequisites passed')
        return write(setup,cfg)
    assert len(records)==32
    result = score.summarize(prices,masks)
    data = dict(setup=digest(setup),records=records,raw=raw,
                storage=totals(cfg,records,previous[1]),**result)
    if verify:
        assert data==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),data)
    print('Ordinary',result['replicated'],'additional',result['beyond'],'overall',result['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))

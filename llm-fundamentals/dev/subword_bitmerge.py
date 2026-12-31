"""F469. Learn to merge two hard messages. Try the same operation on a larger history."""
from pathlib import Path
import sys

import numpy as np
import torch

import bitmerge_fit as fit
import bitmerge_io as io
import bitmerge_score as score
import envelope_io as fields
import listener_adapter as bridge
import subword_chain as chain
import subword_envelope as envelope
import subword_keypairs as prior
from subword_common import HERE, bind, digest, fingerprint, load, observations, stream, write
from subword_countwords import store

SPEC = HERE.parent/'tasks/00457-subword-bitmerge.json'
MODULES = prior.MODULES+['subword_bitmerge','bitmerge_score','bitmerge_fit','bitmerge_io',
                          'bitmerge_panel','audit469','test_subword_bitmerge']


def sources(out,root):
    parent = root/'exp_00466/001_keypairs'
    old,models,writer,readers,_,book,_,_,inputs = prior.sources(parent,root)
    verified = load(parent/'verified.json')
    assert verified==load(parent/'scores.json') and verified['decision']=='success'
    assert verified['setup']==digest(parent/'setup.json')
    assert all(load(parent/'setup.json')[k]==v for k,v in old.items())
    corpus = root/'exp_00257/001_corpus'
    cfg = bind(corpus,SPEC,MODULES)
    src = load(out/'source.json')
    assert src['packet']==digest(out/'selection.npz')
    assert src['original']==digest(root/'exp_00348/001_gap/panel.npz')
    with np.load(out/'selection.npz') as z:
        cases = {k:z[k] for k in ('base','other')}
        pilots = z['pilot']
        offsets = z['starts']
    assert len(offsets)==len(np.unique(offsets))==fit.STEPS*fit.BATCH
    assert min(offsets)>=212000000 and (offsets%4==0).all()
    train = np.lib.stride_tricks.sliding_window_view(stream(corpus,'train'),118)[offsets]
    assert train.shape==(2097152,118)
    letters = np.array([any(65<=n<=90 or 97<=n<=122 for n in bytes.fromhex(h))
                        for h in load(corpus/'pieces.json')])
    frequency = np.array(load(corpus/'verified.json')['splits']['train']['frequencies'])
    tags = {k:{d:score.groups(v,letters,frequency,d) for d in ('2','4')} for k,v in cases.items()}
    assert all(v.shape==(8192,214) for v in cases.values()) and pilots.shape==(512,214)
    cfg.update(source=digest(out/'source.json'),f466=digest(parent/'verified.json'),f463=old['f463'],
               models=old['models'],writer=old['writer'],fixed=old['fixed'],scaling=old['scale'],
               leaf=old['receivers']['JointBit'],stream=fingerprint(train))
    return cfg,models,writer,readers['JointBit'],book,cases,tags,pilots,train,inputs


def frozen(models,writer,leaf,cfg):
    chain.prior.immutable(models,cfg)
    assert bridge.state(writer)==cfg['writer'] and bridge.state(leaf)==cfg['leaf']
    assert all(p.grad is None and not p.requires_grad for m in (writer,leaf) for p in m.parameters())


@torch.no_grad()
def replay(models,writer,leaf,previous):
    q,s,rows = previous
    bank = envelope.inputs('JointBit',rows,models,writer,None)
    records = {}
    def save(label,rec,price):
        assert store(q,'base'+label,rec,True)[0]==s['raw']['base'+label]
    envelope.learned(q,'base','JointBit',models['B'],leaf,rows,bank,True,save,records)
    assert len(records)==2 and all(v==s['records'][k] for k,v in records.items())
    print('F463 original and displaced bytes and scores agree')


def preflight_steps(out,models,writer,leaf,sample):
    lm = models['B']
    whole = fit.features(sample[:,:192],models,writer)
    y = fields.numbers(sample[:,192:])
    directory = out/'probe'
    directory.mkdir(exist_ok=True)
    for name in score.ARMS:
        model = fit.fresh(name,leaf)
        def archive(k,z):
            return io.edge(directory,k,z,False,{})
        with torch.no_grad():
            last = io.messages(leaf.emit,whole[:,-1])
            for k,root in io.merge(model,whole,archive):
                if not k.endswith('Reverse'):
                    assert torch.equal(root,last)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                prefix = model.message.receive(lm,last,y[:,:14])
            chain.causal(lm,prefix[:256],y[:256,14:])
        del model
        fit.check_update(name,lm,leaf,whole[:,2:],y)
    print('Initial identity and isolated updates passed')


@torch.no_grad()
def raw(out,mode,cases,tags,models,book,prices,files,saved):
    checking = mode!='preflight'
    lm = models['B']
    observations = {}
    for name,rows in cases.items():
        t = fields.numbers(rows[:,206:])
        def save(label,payload):
            rec,prices[name][label] = payload
            if checking:
                saved[name+label] = store(out,name+label,rec,mode=='verify')[0]
        def text(label,src):
            save(label,io.raw(out,name+label,src,lm,t,checking,files))
        for length in (14,16,62,110,206):
            text('Raw'+str(length),rows[:,206-length:206])
        for depth,span in [('2',48),('4',96)]:
            alter = rows[:,192-2*span:206].copy()
            alter[:,:span] = np.roll(alter[:,:span],len(rows)//2,axis=0)
            text('RawSwap'+depth,alter)
        save('Huffman',io.huffman(out,name+'Huffman',rows[:,144:206],book,lm,t,checking,files))
        observations[name] = score.qualify(prices[name],tags[name])
        print(name,'raw evidence',observations[name])
    return observations


@torch.no_grad()
def evaluate(out,kind,model,lm,cases,banks,prices,files,saved,verify):
    for name,rows in cases.items():
        t = fields.numbers(rows[:,206:])
        def archive(k,z):
            return io.edge(out,name+k,z,verify,files)
        if kind=='Original':
            options = [('Original',io.messages(model.emit,banks[name][:,-1]))]
            listener = model
        else:
            options = io.merge(model,banks[name],archive)
            listener = model.message
        for k,z in options:
            rec,prices[name][k] = io.root(out,name+k,listener,lm,rows[:,144:206],t,z,verify,files)
            saved[name+k] = store(out,name+k,rec,verify)[0]
        if kind=='Latest':
            for level in ('2','4'):
                np.testing.assert_array_equal(prices[name][kind+level],prices[name][kind+level+'Swap'])


def main(mode,out,root):
    torch.cuda.set_per_process_memory_fraction(.52)
    cfg,models,writer,leaf,book,cases,tags,pilots,train,previous = sources(out,root)
    score.checks()
    setup = out/'setup.json'
    prices = {k:{} for k in cases}
    files,saved = {},{}
    if mode=='preflight':
        replay(models,writer,leaf,previous)
    else:
        initial = load(setup)
        assert all(initial[k]==v for k,v in cfg.items())
    cfg['controls'] = raw(out,mode,cases,tags,models,book,prices,files,saved)
    if mode=='preflight':
        preflight_steps(out,models,writer,leaf,pilots)
        frozen(models,writer,leaf,cfg)
        n = sum(m['old'] for tests in cfg['controls'].values() for m in tests.values())
        counts = dict(stories=16384,pilot=512,offsets=len(train),old=n,
                      original=8192,raw=4,updates=5,bytes=16384,causal=256,decisions=3)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
        print('All prerequisites passed')
        return write(setup,cfg)
    assert initial['controls']==cfg['controls']
    verify = mode=='verify'
    lm = models['B']
    banks = {k:fit.features(v[:,:192],models,writer) for k,v in cases.items()}
    evaluate(out,'Original',leaf,lm,cases,banks,prices,files,saved,verify)
    pilot = fit.features(pilots[:,96:192],models,writer)
    answer = fields.numbers(pilots[:,192:])
    labels = fields.numbers(train[:,96:])
    host = fit.cache(train,models,writer)
    stamp = fingerprint(host.numpy())
    training = {}
    for kind in score.ARMS:
        layer,training[kind] = fit.fit(kind,leaf,lm,host,labels,pilot,answer,out,verify)
        evaluate(out,kind,layer,lm,cases,banks,prices,files,saved,verify)
        frozen(models,writer,leaf,cfg)
        del layer
        print(kind,'complete. Peak memory in bytes',torch.cuda.max_memory_reserved())
    assert len({training[k]['learned'] for k in ('Tree','Latest','Broken')})==1
    reports = {k:score.assess(v,tags[k]) for k,v in prices.items()}
    changed = {k:io.changed(out,k,score.ARMS,len(v)) for k,v in cases.items()}
    totals = score.combine(reports)
    result = dict(setup=digest(setup),training=training,features=stamp,files=files,raw=saved,
                  reports=reports,changed=changed,**totals)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(totals)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))

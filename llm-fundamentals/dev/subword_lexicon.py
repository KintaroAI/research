"""F326. Test the reuse of a shared vocabulary on held-out excerpts."""
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import digest,load
from subword_holdout import write
import subword_countwords as counts
import breadth_probe as probe
import lexicon_model as model
import lexicon_eval as key


HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00314-subword-lexicon.json'
MODULES = ('audit257','story_corpus','subword_holdout','subword_countwords','breadth_probe',
           'lexicon_model','lexicon_eval','subword_lexicon','test_subword_lexicon','audit326')
PRIORS = (257,299,310,312,313,315)


def equal(a,b):
    np.testing.assert_array_equal(a,b,strict=True)


def portion(r):
    return {k:{x:r[k][x] for x in ('estimate','episodes','ci95')} for k in ('intact','neutral')}


def check_scores(sim,reference):
    shares = probe.votes(sim[:2]).diagonal(axis1=-2,axis2=-1)
    for hit,k in zip(shares,('intact','neutral'),strict=True):
        for field,score in probe.interval(hit).items():
            counts.close(score,reference[k][field])


def prior_controls(f310,f312,f315,prior,ids,pos):
    """Freeze all external references. F312 Fit48 is a descriptive score only."""
    refs = {}
    for name in ('Trigram','Adjacent','Both'):
        path = f310/(name+'.npz')
        row = prior[310]
        assert digest(path) == row['raw'][name]
        r = row['views'][name]
        with np.load(path) as f:
            sim = f['sim']
            check_scores(sim,r)
            if name=='Both':
                decoded = f['decoded']
                available = probe.performance(sim,source=ids,decoded=decoded,pos=pos)
                assert available['exact']['estimate'] >= .90
                for tag in ('exact','marker','uniform','joint'):
                    counts.close(available[tag]['episodes'],r[tag]['episodes'])
        refs['Neural' if name=='Adjacent' else name] = portion(r)
    path = f315/'Counts.npz'
    assert digest(path)==prior[315]['raw']['Counts']
    with np.load(path) as f:
        r = prior[315]['views']['Counts']
        check_scores(f['sim'],r)
        refs['Counts'] = portion(r)
    path = f312/'Synopsis-Fit48.bin'
    assert digest(path)==prior[312]['raw'][path.name]
    ranked = np.fromfile(path,dtype='u1').reshape(1536,48)
    bits = np.unpackbits(ranked,axis=-1,bitorder='little')
    words = bits.reshape(2,*key.SHAPE,32,12) @ (1 << np.arange(12))
    sim = (words[:,:,:,:,None,:]==words[:,:,::-1,None,:,:]).sum(-1)
    r = prior[312]['views']['Synopsis']
    check_scores(sim,r['Count48'])
    for item in ('Count48','Fit48'):
        refs[item] = portion(r[item])
    return refs,decoded


def oracle(edits,pos,markers,words):
    """An evaluator-only table maps all four words to the same literal address."""
    labels = np.full(model.VOCAB,8)
    labels[markers] = np.arange(8)[:,None]
    at = np.take_along_axis(edits,pos[None,...,None],axis=4)[...,0]
    symbol = labels[at]
    x = np.arange(9*16).reshape(9,16)[symbol]
    wire = key.pack(np.concatenate([x,x[:1]]))
    raw = key.binary(key.read(wire))
    sim = key.cross(raw)
    correct = probe.votes(sim).diagonal(axis1=-2,axis2=-1)
    assert (correct[0]==1).all() and (correct[2:9]==0).all() and (correct[1]==.125).all()
    vote = probe.assess(sim[:9])
    assert all((vote[k] == np.eye(8)).all() for k in ('fixed','rotated'))
    single,_ = key.transfer(raw[:2],words)
    assert single['intact']==1 and single['neutral']==.125
    for item in range(8):
        assert set(at[0,:,:,item].ravel())==set(markers[item])
        assert np.array_equal(at[0,:,:,item],markers[item,words[:,:,item]])
    return dict(oracle=int((correct[0]==1).sum()),tied=int((correct[1]==.125).sum()),
                displace=int((correct[2]==0).sum()))


def evidence(cells):
    spec = load(SPEC)
    entries = spec['input']+spec['control']+spec['measurement']
    assert set(cells)=={item['group'] for item in entries}
    checks = []
    for item in entries:
        name = item['group']
        assert item['metric']=='errors' and item['op']=='==' and item['limit']==0
        assert cells[name]>=item['min_count']
        checks.append(dict(group=name,metric='errors',value=0,count=cells[name]))
    return checks


def inputs(f257,f299,f310,f312,f313,f315):
    import test_subword_lexicon as tests
    paths = (f257,f299,f310,f312,f313,f315)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    code = {name:digest(HERE/(name+'.py')) for name in MODULES}
    cfg = dict(spec_sha256=digest(SPEC),code=code,torch=str(torch.__version__),numpy=np.__version__,
               threads=torch.get_num_threads(),seed=model.SEED,checkpoints=list(model.CHECKS))
    prior,meta = {},{}
    for n,p in zip(PRIORS,paths,strict=True):
        v = prior[n] = load(p/'verified.json')
        assert v == load(p/'scores.json') and v['setup']==digest(p/'setup.json')
        cfg[f'f{n}'] = digest(p/'verified.json')
        meta[n] = load(p/'setup.json')
    for m in meta.values():
        for k,h in code.items():
            if k in m['code']:
                assert m['code'][k]==h
        for n in PRIORS:
            if f'f{n}' in m:
                assert m[f'f{n}']==cfg[f'f{n}']
    assert meta[312]['f310']==meta[315]['f310']==cfg['f310']
    assert meta[310]['f313']==meta[315]['f313']==cfg['f313']
    assert meta[310]['f299']==meta[315]['f299']==cfg['f299']
    assert prior[257]['decision']==prior[313]['decision']=='success'
    assert all(not row['hits'] for row in prior[313]['training'].values())
    for split in ('train','validation'):
        assert digest(f257/(split+'.bin'))==prior[257]['splits'][split]['sha']
    offsets,rows = counts.draw(np.memmap(f257/'train.bin',dtype='<u2',mode='r'))
    assert counts.stamp(rows)==meta[299]['stream']==meta[315]['stream']
    assert counts.stamp(offsets)==meta[299]['offsets']==meta[315]['offsets']
    assert rows.shape==(1024,256,80) and rows.max()<model.VOCAB
    assert (rows[:,:,64:]!=np.roll(rows[:,:,64:],1,axis=1)).any(2).all()
    schedule = model.sequence()
    for name in ('offsets','Adjacent-updates','Rotate-updates'):
        path = f299/(name+'.npz')
        assert digest(path)==prior[299]['raw'][name]
        with np.load(path) as f:
            if name=='offsets':
                equal(f['starts'],offsets)
            else:
                equal(f['order'],schedule)
    df,idf = counts.idf(rows)
    with np.load(f315/'Counts.npz') as f:
        equal(f['idf'],idf)
        equal(f['df'],df)
    val = np.fromfile(f257/'validation.bin',dtype='<u2')
    val = val[96*np.arange(1024)[:,None]+np.arange(80)]
    assert val.max()<model.VOCAB
    assert digest(f313/'panel.npz')==prior[313]['raw']
    with np.load(f313/'panel.npz') as p:
        edits = probe.edit(p)
        words,pos,markers = p['word'],p['pos'],p['markers']
    assert counts.stamp(edits)==meta[310]['edits']
    assert digest(f310/'edits.npz')==prior[310]['raw']['edits']
    with np.load(f310/'edits.npz') as f:
        equal(edits,f['ids'])
        equal(pos,f['pos'])
    ids = edits[0]
    keep = key.separate(ids)
    assert keep.sum(-1).min()>=5 and np.take_along_axis(keep,pos[...,None],3).all()
    for pair,masks in zip(ids,keep,strict=True):
        assert not set(pair[0][masks[0]]).intersection(pair[1][masks[1]])
    refs,decoded = prior_controls(f310,f312,f315,prior,ids,pos)
    refs['Raw'] = portion(key.score(key.subwords(edits,keep),ids,decoded,pos))
    observed = oracle(edits,pos,markers,words)
    observed.update(prior=len(prior),pairs=offsets.size,ordering=len(schedule),
                    panels=words.size,separated=int((keep.sum(-1)>=5).sum()),
                    references=len(refs),optimizer=tests.optimizer(),bits=tests.bits(),
                    terms=tests.controls(),support=tests.support())
    cfg.update(stream=counts.stamp(rows),offsets=counts.stamp(offsets),ordering=counts.stamp(schedule),
               idf=counts.stamp(idf),validation=counts.stamp(val),edits=counts.stamp(edits),
               surviving=[int(keep.sum(-1).min()),int(keep.sum()),int(keep.sum(-1).max())],
               observations=evidence(observed))
    return cfg,rows,idf,torch.tensor(val,dtype=torch.long),refs,(edits,keep,pos,words,decoded)


def load_train(out,name,reference,idf,val):
    training = reference['training'][name]
    k = name+'-updates'
    assert reference['raw'][k]==digest(out/(k+'.npz'))
    with np.load(out/(k+'.npz')) as f:
        payload = dict(f)
    equal(payload['order'],model.sequence())
    equal(payload['rates'],model.rates())
    assert payload['stats'].shape==(8192,6) and np.isfinite(payload['stats']).all()
    k = name+'-weights'
    assert reference['raw'][k]==digest(out/(k+'.npz'))
    trained = model.Code(idf)
    with np.load(out/(k+'.npz')) as f:
        equal(f['idf'],trained.idf.numpy())
        trained.load_state_dict({key:torch.from_numpy(a) for key,a in f.items()})
    row,sim = model.validate(trained,val)
    assert row==training['history']['8192'] and training['steps']==8192
    equal(sim,payload['validation'][-1])
    return trained,training['history'],payload,training['seconds']


def measure(trained,panel):
    edits,keep,pos,words,decoded = panel
    z = np.concatenate((trained.emit(edits),trained.emit(edits[0],keep)[None]))
    return key.from_scores(z,edits[0],decoded,pos,words)


def main(mode,out,*paths):
    assert mode in ('preflight','run','verify')
    model.setup()
    cfg,rows,idf,val,prior,panel = inputs(*paths)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        print('Qualified',cfg['observations'],flush=True)
        return write(out/'setup.json',cfg)
    assert cfg==load(out/'setup.json')
    replay = mode=='verify'
    old = load(out/'scores.json') if replay else None
    raw,sizes,models,training = {},{},{},{}
    def save(name,arrays):
        raw[name],sizes[name] = counts.store(out,name,arrays,replay)
    initial = model.Code(idf)
    save('Initial-weights',model.state(initial))
    baseline,initial_scores = model.validate(initial,val)
    # No category measurements feed training or control the schedule.
    for name in model.ARMS:
        if name=='Initial':
            trained = initial
        else:
            trained,history,log,elapsed = (load_train(out,name,old,idf,val) if replay else
                                         model.fit(idf,rows,val,name=='Rotated'))
            assert history['0']==baseline and 0<elapsed<=2700
            equal(log['validation'][0],initial_scores)
            save(name+'-updates',log)
            save(name+'-weights',model.state(trained))
            training[name] = dict(history=history,seconds=elapsed,steps=len(log['stats']))
        models[name],arrays = measure(trained,panel)
        save(name,arrays)
    for name in model.ARMS:
        row = models[name]['16']
        print(name,'intact',row['intact']['estimate'],'neutral',row['neutral']['estimate'],
              'separate',row['separate']['estimate'],'joint',row['joint']['estimate'],
              'transfer',row['transfer']['intact'],flush=True)
    result = dict(setup=digest(out/'setup.json'),raw=raw,archive_bytes=sizes,training=training,
                  references=prior,views=models,**key.comparisons(models,prior))
    print('F326',result['decision'],result['gates'],result['evidence'])
    if replay:
        assert result==old
    write(out/('verified.json' if replay else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9
    main(sys.argv[1],*map(Path,sys.argv[2:]))

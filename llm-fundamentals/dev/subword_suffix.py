"""F325. Choose one exact record before the protected 96-ID suffix, then predict."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import audit325
import prefix_adapter as scoring
import subword_retrieve as old
import subword_open as reader
import suffix_panel as panel
import suffix_probe as probe
from subword_common import bind, digest, load, observations, write

MODULES = sorted(set(old.MODULES)|set(panel.code())|{
    'subword_suffix','suffix_probe','test_subword_suffix','audit325','audit311'})
eq=np.testing.assert_array_equal


def inputs(out,data,cache):
    sources=panel.paths(data)
    cfg=bind(sources[257],panel.SPEC,MODULES)
    assert '4090' in cfg['device'] and torch.get_float32_matmul_precision()=='highest'
    for i,sha in panel.VERIFIED.items():
        path=sources[i]
        assert digest(path/'verified.json')==sha
        r=load(path/'verified.json')
        assert r==load(path/'scores.json')
        assert digest(path/'setup.json')==(r['training']['setup'] if i==258 else r['setup'])
        cfg[f'f{i}']=sha
        if i==257:
            assert digest(cache/'manifest.json')==load(path/'setup.json')['manifest']
        if i==258:
            assert digest(path/'terminal.pt')==r['training']['weights']
        if i==263:
            assert digest(path/'Mean.pt')==r['updates']['Mean']['weights']
        if i==289:
            assert digest(path/'Both.pt')==r['training']['Both']['weights']
            assert digest(path/'Both-val.npz')==r['raw']['Both-val']
        if i in (293,301):
            for stem in (['results-Full','examples'] if i==293 else ['key-Both']):
                assert digest(path/(stem+'.npz'))==r['raw'][stem]
    source=load(out/'source.json')
    assert source['code']==panel.code() and source['spec']==cfg['spec_sha256']
    assert source['panel']==digest(out/'panel.npz') and source['rows']==digest(out/'rows.json')
    cfg.update(source=digest(out/'source.json'))
    with np.load(out/'panel.npz',allow_pickle=False) as f:
        packet=dict(f)
    rows=load(out/'rows.json')
    lm=reader.reader('Dense',sources[258],None,None).requires_grad_(False)
    models=old.writer('Both',sources[263],None,sources[289])
    cfg.update(frozen=old.frozen((lm,*models)),
               parameters=[sum(p.numel() for p in m.parameters()) for m in (lm,*models)])
    assert cfg['frozen'][0]==load(sources[293]/'setup.json')['frozen']
    pieces=[bytes.fromhex(v) for v in load(sources[257]/'pieces.json')]
    return cfg,sources,rows,packet,lm,models,pieces


def names(lm,histories,labels):
    # The candidate labels enter only as output indices.
    y=np.repeat(labels,2,axis=0).reshape(-1,1,2)
    assert len(histories)==len(y)
    return scoring.predict(lm,None,None,old.gpu(histories),old.gpu(y))


def story(lm,past,targets):
    assert targets.shape==(len(past),32)
    x=np.concatenate((past,targets[:,:-1]),axis=1)
    return scoring.predict(lm,None,None,old.gpu(x),old.gpu(targets))


def price(lm,past,suffix):
    """Use the original F258 scorer on three consecutive 32-ID groups per record."""
    assert past.shape==(len(suffix),64) and suffix.shape[1]==96
    combined=np.concatenate((past,suffix),axis=1)
    costs=[]
    for i in (64,96,128):
        costs.append(story(lm,combined[:,:i],combined[:,i:i+32])['cost'])
    return np.concatenate(costs,axis=1)


def references(sources,lm,models):
    with np.load(sources[293]/'examples.npz') as f:
        # The F301 FP16 projection runs on 256-row batches. Preserve that
        # width even for the short queries to reproduce the bytes exactly.
        queries=f['text'][:256,528:544]
        words=f['text'][:32]
        labels=f['labels'][:32,0]
        prompt=f['context'][:32].reshape(-1,544)
    y=story(lm,words[:,:544],words[:,544:])
    y['names']=names(lm,prompt,labels)
    with np.load(sources[293]/'results-Full.npz') as f:
        for k in y:
            eq(y[k],f[k][:32])
    passage=old.send(models,words[:,:512].reshape(-1,64))[0]
    query=old.send(models,queries)[0]
    with np.load(sources[301]/'key-Both.npz') as file,np.load(sources[289]/'Both-val.npz') as val:
        eq(passage,file['pwire'][:len(passage)])
        eq(query,file['qwire'][:len(query)])
        for tag in ('p','q'):
            eq(file[tag+'val'],val[tag+'wire'])
    return 32


def centers(sources):
    with np.load(sources[301]/'key-Both.npz') as f:
        return f['pval'],f['qval']


def clock(tag,table,callback,*args):
    assert tag not in table
    torch.cuda.synchronize()
    t=time.perf_counter()
    value=callback(*args)
    torch.cuda.synchronize()
    table[tag]=time.perf_counter()-t
    return value


def index(models,ids,mean,chunks):
    wire=old.send(models,ids)[0]
    flat=probe.key(wire,mean,chunks)
    bits=probe.signs(flat)
    return wire,flat,bits


def rank(lm,models,pieces,sources,histories,priority,timing):
    # No labels, continuation IDs, positions of changed names, or evaluator groups here.
    blocks,suffix=probe.split(histories)
    pval,qval=centers(sources)
    pw,p,ps=clock('index',timing,index,models,blocks.reshape(-1,64),pval,1)
    qw,q,qs=clock('query',timing,index,models,suffix.reshape(-1,16),qval,6)
    def cosine():
        return np.einsum('ijk,ik->ij',p.reshape(-1,3,512),q)
    def conditional():
        # Cost of the observed 96 IDs after each candidate. No future input.
        return price(lm,blocks.reshape(-1,64),np.repeat(suffix,3,axis=0)).reshape(-1,3,96)
    table=dict(priority=priority,bits=clock('hamming',timing,probe.signed_scores,ps,qs),
               cosine=clock('cosine',timing,cosine),
               price=clock('likelihood',timing,conditional),
               surface=clock('trigram',timing,probe.char3,blocks,suffix,pieces),
               intro=clock('intro',timing,probe.intro,histories,pieces))
    actions=clock('selection',timing,probe.pick,table)
    assert all(np.isfinite(x).all() for x in table.values())
    return dict(p=pw,q=qw,ps=ps,qs=qs),table,actions


def take(lm,rows,labels,targets=None):
    y=dict(ids=rows,names=names(lm,rows[-2*len(labels):],labels))
    if targets is not None:
        assert len(rows)==len(targets)+2*len(labels)
        y.update(story(lm,rows[:len(targets)],targets))
    return y


def known_cases(lm,history,labels,cues):
    x=history[-2*len(labels):]
    blocks,suffix=probe.split(x)
    addr=np.repeat(cues//64,2)
    right=probe.select(blocks,suffix,addr)
    shifted=probe.select(blocks,suffix,(addr+1)%3)
    for k in range(3):
        ix=addr==k
        eq(right[ix,:64],x[ix,64*k:64*(k+1)])
        eq(right[ix,64:],x[ix,192:])
    eq(shifted[::2],shifted[1::2])
    intact=names(lm,right,labels)
    damaged=names(lm,suffix,labels)
    eq(damaged[:,0],damaged[:,1])
    eq(intact.shape,(24,2,2))
    hits=(intact[:,0,0]>intact[:,0,1])&(intact[:,1,1]>intact[:,1,0])
    return hits.reshape(3,8).sum(1).tolist()


def admission(out,cfg,sources,rows,packet,lm,models,pieces,qualified):
    history,targets,labels,cues=probe.fold(rows,packet,True)
    full=story(lm,history[:64],targets)['cost']
    assert np.isfinite(full).all()
    source=history[:32]
    x=np.concatenate((source,targets[:32,:-1]),axis=1)
    x[:,288:]=(x[:,288:]+1)%10000
    changed=scoring.predict(lm,None,None,old.gpu(x),old.gpu(targets[:32]))['cost']
    eq(changed[:,0],full[:32,0])
    assert not np.array_equal(changed[:,1:],full[:32,1:])
    blocks,suffix=probe.split(source)
    prices=price(lm,blocks[:,2],suffix)
    for j in range(0,96,32):
        check=story(lm,source[:,128:192+j],suffix[:,j:j+32])['cost']
        eq(prices[:,j:j+32],check)
    altered=suffix.copy()
    altered[:,48:]=(altered[:,48:]+1)%10000
    revised=price(lm,blocks[:,2],altered)
    eq(prices[:,:48],revised[:,:48])
    assert not np.array_equal(prices[:,48:],revised[:,48:])
    # Reroute just the center record. No other key or query may change.
    original=old.send(models,blocks.reshape(-1,64))[0].reshape(32,3,-1)
    stolen=source.copy()
    stolen[:,64:128]=np.roll(stolen[:,64:128],1,axis=0)
    substitute,tail=probe.split(stolen)
    outkeys=old.send(models,substitute.reshape(-1,64))[0].reshape(32,3,-1)
    eq(tail,suffix)
    eq(outkeys[:,[0,2]],original[:,[0,2]])
    eq(outkeys[:,1],np.roll(original[:,1],1,axis=0))
    assert (outkeys[:,1]!=original[:,1]).any(1).all()
    priority=probe.priorities(64,len(labels))
    eq(priority[64::2],priority[65::2])
    # Pass an exact key, then exchange two records, through compact lookup.
    raw=probe.key(original.reshape(-1,1024),centers(sources)[0],1)
    words=probe.signs(raw)
    for j in range(3):
        hit=probe.signed_scores(words,words[j::3])
        eq(hit.argmax(1),np.full(32,j))
        assert (np.sort(hit,axis=1)[:,-2]<=364).all()
    cfg['pilot']=dict(wins=known_cases(lm,history,labels,cues),
                      bits=full.reshape(2,32,32).mean((1,2)).tolist(),input=qualified)
    print('Pilot',cfg['pilot'])
    seen=qualified['name_pairs']//3
    cells=dict(archives=(0,9),natural=(0,1056),unrelated=(0,1056),
               reference=(0,references(sources,lm,models)),ordinary=(sum(z>=np.log2(10000)
                        for z in cfg['pilot']['bits']),64),
               causal=(0,32),separate=(0,32),boundaries=(0,probe.boundary_checks()),
               addresses=(0,3),alignment=(0,3))
    for j,n in enumerate(cfg['pilot']['wins']):
        cells['gap'+str(j)]=(0,seen)
        cells['usable'+str(j)]=(int(n<2),8)
    # Convert any NumPy scalar count to a standard number in the ledger.
    cfg['observations']=observations(panel.SPEC,{k:(int(v),n) for k,(v,n) in cells.items()})
    assert cfg['frozen']==old.frozen((lm,*models))
    write(out/'setup.json',cfg)


@torch.no_grad()
def main(mode,out,data,cache):
    assert mode in ('preflight','run','verify')
    verify=mode=='verify'
    torch.set_float32_matmul_precision('highest')
    if mode=='preflight':
        qualified=audit325.qualify(out,data,cache)
    cfg,sources,rows,packet,lm,models,pieces=inputs(out,data,cache)
    if mode=='preflight':
        return admission(out,cfg,sources,rows,packet,lm,models,pieces,qualified)
    setup=load(out/'setup.json')
    assert all(item['value']==0 for item in setup.pop('observations'))
    assert setup.pop('pilot') and setup==cfg
    history,targets,labels,cues=probe.fold(rows,packet,False)
    priority=probe.priorities(len(targets),len(labels))
    timing={}
    keys,table,choices=rank(lm,models,pieces,sources,history,priority,timing)
    raw={}
    def save(name,arrays):
        raw[name]=reader.store(out,name,arrays,verify)
    save('keys',keys)
    save('signals',table)
    save('addresses',choices)
    blocks,suffix=probe.split(history)
    results={}
    def read(name,x,y):
        results[name]=clock('read-'+name,timing,take,lm,x,labels,y)
        save('results-'+name,results[name])
    for name,addr in choices.items():
        take_ids=clock('fetch-'+name,timing,probe.select,blocks,suffix,addr)
        read(name,take_ids,targets)
    read('Suffix',suffix,targets)
    read('Full',history,targets)
    correct=probe.select(blocks[len(targets):],suffix[len(targets):],np.repeat(cues//64,2))
    read('Located',correct,None)
    assert old.frozen((lm,*models))==cfg['frozen']
    for name,r in results.items():
        assert all(np.isfinite(a).all() for a in r.values())
    result=dict(setup=digest(out/'setup.json'),raw=raw,
                **probe.evaluate(results,choices,targets,cues))
    for k,rec in result['arms'].items():
        print(k,rec['wins'],[rec.get(x,{}).get('bits') for x in ('natural','unrelated')])
    print(result['decision'],result['vs_recent']['Guard'])
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        assert all(np.isfinite(v) and v>0 for v in timing.values())
        write(out/'timings.json',timing)
        write(out/'scores.json',result)
    print('Seconds',timing)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(sys.argv[1],*map(Path,sys.argv[2:]))

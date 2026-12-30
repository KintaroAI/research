"""F400. Choose the same passage for both versions of an earlier name."""
from pathlib import Path
import sys
import numpy as np
import torch

from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_countwords import store
import subword_confirm as confirm
import backtrack_probe as task

SPEC=HERE.parent/'tasks/00388-subword-backtrack.json'
MODULES=sorted(set(confirm.CODE)|{'subword_countwords','backtrack_probe','subword_backtrack',
                                 'audit400','test_subword_backtrack'})
width=confirm.width
ref=confirm.prior.old
eq=np.testing.assert_array_equal


def inputs(root):
    corpus=root/'exp_00257/001_corpus'
    cfg=bind(corpus,SPEC,MODULES)
    paths={k:root/f'exp_{k:05d}'/('001_'+name) for k,name in
           [(258,'dense'),(325,'suffix'),(370,'offset'),(376,'width'),(386,'confirm'),(392,'donor')]}
    for k,p in paths.items():
        v=load(p/'verified.json')
        cfg['f'+str(k)]=digest(p/'verified.json')
        assert v==load(p/'scores.json')
        c=load(p/'setup.json')
        if k==258:
            assert digest(p/'terminal.pt')==v['training']['weights']
            assert digest(p/'setup.json')==v['training']['setup']
            continue
        assert digest(p/'setup.json')==v['setup'] and cfg['f257']==c['f257']
        if k==370:assert digest(p/'Random-4096.pt')==v['training']['hashes']['Random-4096']
        if k in (325,376,386):
            assert digest(p/'source.json')==c['source']
            src=load(p/'source.json')
            assert digest(p/'panel.npz')==src['panel'] and digest(p/'rows.json')==src['rows']
        if k in (325,386,392):
            for tag,h in v['raw'].items():assert digest(p/(tag+'.npz'))==h
    assert load(paths[392]/'setup.json')['f386']==cfg['f386']
    old=paths[325]
    prior=paths[386]
    c=load(prior/'setup.json')
    lm=ref.reader.reader('Dense',paths[258],None,None).requires_grad_(False)
    state=torch.load(paths[370]/'Random-4096.pt',weights_only=True,map_location='cpu')
    model=width.model.fresh(state)
    model.load_state_dict(state)
    model.cuda().eval().requires_grad_(False)
    cfg['frozen']=ref.old.frozen((lm,model))
    assert cfg['frozen']==c['frozen'][:2]
    vocab=[bytes.fromhex(s) for s in load(corpus/'pieces.json')]
    letters=confirm.rare_index.alphabet(vocab)
    eq(letters,model.letters.cpu().numpy())
    rows=load(old/'rows.json')
    with np.load(old/'panel.npz') as z:
        history,y,labels,cue=ref.probe.fold(rows,dict(z),False)
    pairs=history[len(y):].reshape(task.COUNT,2,288)
    eq(pairs[:,0,192:],pairs[:,1,192:])
    for item,pos,answer in zip(pairs,cue,labels,strict=True):
        for v,k in zip(item[:,pos],answer,strict=True):assert vocab[v].strip()==vocab[k].strip()
    docs=[r['doc'] for j,r in enumerate(rows['names']) if j%136>=8]
    bg=[]
    for k,n in [(386,22656),(376,770)]:
        docs.extend(r['doc'] for r in load(paths[k]/'rows.json')['fill'][256:256+n])
        with np.load(paths[k]/'panel.npz') as z:bg.append(z['fill'][256:256+n])
    assert len(docs)==len(set(docs))==task.COUNT+23426
    config=task.schedule()
    cfg['layout']={k:fingerprint(x) for k,x in config.items()}
    return cfg,lm,model,letters,c['rules'],old,prior,pairs,labels,cue,np.vstack(bg),config


def baselines(old,lm,pairs,labels,cue):
    out={}
    rows=pairs.reshape(-1,288)
    located=ref.probe.select(*ref.probe.split(rows),np.repeat(cue//64,2))
    for tag,x,count in [('Suffix',rows[:,192:],0),('Full',rows,296),
                         ('Recent',rows[:,128:],116),('Located',located,329)]:
        out[tag]=ref.names(lm,x,labels)
        with np.load(old/f'results-{tag}.npz') as f:eq(out[tag],f['names'])
        assert task.win(out[tag]).sum()==count
    return out


def rank(keys,vectors,letters,x,q):
    layout=width.index.build(keys)
    return dict(Tree=width.index.search(layout,keys,vectors,64)[2],
                Rare=confirm.rare_index.Rare(x,letters).batch(q)[0])


def choose(lm,x,q,ranks,rules):
    reference=confirm.prior.prior.reference_cost(lm,q)
    for name,top in ranks.items():
        ids=top[:,:2]
        rows=x[ids].reshape(-1,64)
        prices=ref.price(lm,rows,np.repeat(q,2,axis=0)).reshape(len(q),2,96)
        winner,features=confirm.probe.prior.signals(prices,reference)
        decision=confirm.probe.select('Two' if name=='Tree' else 'Rare2',features,rules)
        yield name,dict(rank=winner,features=features,observed=prices,**decision)


def previous(p,lm,letters,rules):
    with np.load(p/'bank.npz') as z:bank,ix=z['bank'][0],z['query'][0,:32]
    with np.load(p/'panel.npz') as z:
        text=z['active'][256:]
        x=np.vstack([text[:,:64],z['fill'][256:]])[bank]
        q=text[ix,160:256]
    with np.load(p/'trace.npz') as z:
        tops=rank(z['keys'][bank],z['q'][:32],letters,x,q)
        eq(z['reference'][:32],confirm.prior.prior.reference_cost(lm,q))
        for name,t in tops.items():eq(t,z[name.lower()][0,:32])
    for name,b in choose(lm,x,q,tops,rules):
        tag='Two' if name=='Tree' else 'Rare2'
        with np.load(p/f'choice-{tag}.npz') as z:
            for k,v in b.items():
                if k=='score':np.testing.assert_allclose(v,z[k][:32],rtol=1e-12,atol=1e-12)
                else:eq(v,z[k][:32])


def routes(lm,m,letters,rules,record,address,q):
    x=record[address]
    keys=width.encode(m,x)
    vectors=width.encode(m,np.vstack([q,q[:128]]))[:len(q)]
    tops=rank(keys,vectors,letters,x,q)
    out={}
    for name,b in choose(lm,x,q,tops,rules):
        chosen=address[tops[name][:,:2]]
        out[name+'Top']=chosen
        out[name+'AnchorTime']=chosen[np.arange(len(q)),b['rank']]
        out[name+'Accept']=b['accepted']
        for k in ('score','observed','features','rank'):out[name+k]=b[k]
    return out


@torch.no_grad()
def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    out.mkdir(exist_ok=True,parents=True)
    cfg,lm,m,letters,rules,old,prior,pairs,labels,cue,bg,config=inputs(root)
    setup=out/'setup.json'
    if mode!='preflight':
        recorded=load(setup)
        assert recorded.pop('observations') and recorded==cfg
    a=dict(cue=cue,**config,**baselines(old,lm,pairs,labels,cue))
    print('All four original baselines reproduced',flush=True)
    if mode=='preflight':
        previous(prior,lm,letters,rules)
        task.controls()
        record=task.placement(config,pairs,bg,0)
        addr=config['address']
        eq(record[addr][np.argsort(addr)],record[:task.SIZE])
        known=task.paths(config['home'][:,-1],config['sample'])['Walk']
        prompt=task.intervention(known,record,pairs,config['home'])
        eq(prompt,pairs)
        eq(ref.names(lm,prompt.reshape(-1,288),labels),a['Full'])
        assert ref.old.frozen((lm,m))==cfg['frozen']
        check=dict(sources=4,queries=len(pairs),baselines=4,prior=32,chronology=len(pairs),causal=2,thresholds=4)
        cfg['observations']=observations(SPEC,{k:(0,v) for k,v in check.items()})
        return write(setup,cfg)
    both=[]
    for swap in (0,1):
        record=task.placement(config,pairs,bg,swap)
        b=routes(lm,m,letters,rules,record,config['address'],pairs[:,0,192:])
        for name in task.SEARCH:
            for form,addr in task.paths(b[name+'AnchorTime'],config['sample']).items():
                prompt=task.intervention(addr,record,pairs,config['home'])
                alter=(addr==config['home'][np.arange(len(cue)),cue//64,None]).any(1)
                eq((prompt[:,0]!=prompt[:,1]).sum(1),alter.astype(int))
                b[name+form]=ref.names(lm,prompt.reshape(2*task.COUNT,-1),labels)
                b[name+form+'Path']=addr
            print(name,swap,'scored',flush=True)
        both.append(b)
    a.update({k:np.stack([b[k] for b in both]) for k in both[0]})
    assert ref.old.frozen((lm,m))==cfg['frozen']
    result=task.describe(a)
    verify=mode=='verify'
    result.update(setup=digest(setup),raw={'reads':store(out,'reads',a,verify)[0]})
    if verify:assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(result['tests'],flush=True)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))

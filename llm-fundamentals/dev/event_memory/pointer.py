"""F672. Learn which word to copy. Transmit three ID/score pairs only."""
from itertools import combinations
from pathlib import Path
import json
import sys

import numpy as np
from tokenizers import Tokenizer
import torch
from torch import nn
import torch.nn.functional as F

from . import features, geometry, panel, writer
from .common import LENGTHS, configure, decision, dump, gate, sha, stats, targets

EXTRA = 'Tommy Benny Teddy Sammy Fred Andy Freddy Remy Peter Jerry Mimi Lisa'.split()
SEED = 672


def vocabulary(tok,names=EXTRA):
    words = panel.vocab(tok)
    lookup = {bytes.fromhex(h):i for i,h in enumerate(json.loads((tok/'pieces.json').read_text()))}
    additions = {w:lookup[(' '+w).encode()] for w in names}
    assert len(set(additions.values())-set(words.values()))==len(names)
    return additions


def new_cases(tok,names=EXTRA):
    tokenizer = Tokenizer.from_file(str(tok/'tokenizer.json'))
    pieces = panel.vocab(tok) | vocabulary(tok,names)
    rows = []
    text = []
    for i,j in combinations(range(len(names)),2):
        for o,obj in enumerate(panel.OBJECTS):
            for t,pattern in enumerate(panel.TEMPLATES):
                for flip,(a,b) in enumerate([(i,j),(j,i)]):
                    text.append(' '+pattern.format(a=names[a],o=obj,b=names[b]))
                    rows.append((a,o,b,i,j,t,flip))
    ids = np.array([r.ids for r in tokenizer.encode_batch_fast(text,add_special_tokens=False)])
    assert ids.shape==(len(rows),8)
    assert all([pieces[w] for w in s.replace('.',' .').split()]==v.tolist() for s,v in zip(text,ids))
    mat = np.array(rows)
    return dict(x=ids,y=mat[:,:3],pair=mat[:,3:5],template=mat[:,5],family=mat[:,5]//2,
                pos=np.zeros(len(mat),dtype=int),flip=mat[:,6])


def dictionaries(tok,names):
    words = panel.vocab(tok)
    if names!=panel.NAMES:
        words.update(vocabulary(tok,names))
    return [np.array([words[w] for w in s]) for s in (names,panel.OBJECTS,names)]


def literal(y,lex):
    return np.stack([words[y[:,i]] for i,words in enumerate(lex)],axis=1)


def labels(ids,lex):
    # Applied after reading the wire. No vocabulary restriction during copying.
    inverse = np.full((3,10000),-1,dtype='i8')
    for i,words in enumerate(lex):
        inverse[i,words] = np.arange(len(words))
    return inverse[np.arange(3),ids]


def pack(ids,scores):
    return np.concatenate([np.ascontiguousarray(x,dtype=d).view('u1').reshape(*ids.shape,2)
                           for x,d in ((ids,'<u2'),(scores,'<f2'))],axis=-1)


def unpack(wire):
    ids = np.ascontiguousarray(wire[...,:2]).view('<u2')[...,0]
    scores = np.ascontiguousarray(wire[...,2:]).view('<f2')[...,0]
    return ids,scores


def reduce(x,values):
    """Lowest index wins a tie. The winning indices never enter the parent."""
    n,k = x.shape
    score = values.astype('<f2').reshape(n,k//8,8,3)
    assert np.isfinite(score).all()
    which = score.argmax(2)
    strengths = score.max(2)
    indices = which+np.arange(k//8)[None,:,None]*8
    ids = np.take_along_axis(x,indices.reshape(n,-1),axis=1).reshape(indices.shape)
    wire = pack(ids,strengths)
    while wire.shape[1]>1:
        _,s = unpack(wire)
        right = s[:,1::2]>s[:,::2]
        wire = np.where(right[...,None],wire[:,1::2],wire[:,::2])
        indices = np.where(right,indices[:,1::2],indices[:,::2])
    return wire[:,0],indices[:,0]


def flat(x,scores,wire,selected):
    ids,best = unpack(wire)
    v = scores.astype('f2')
    assert np.array_equal(v.argmax(1),selected)
    assert np.array_equal(ids,np.take_along_axis(x,selected,axis=1))
    assert np.array_equal(best,v.max(1))
    return ids


class Pointer(nn.Module):
    def __init__(self,lookup):
        super().__init__()
        self.lookup = lookup
        self.queries = nn.Linear(lookup.vectors.shape[-1],3,bias=False)

    def forward(self,x):
        z = self.lookup(x.reshape(-1,8))
        return self.queries(F.layer_norm(z,(z.shape[-1],))).reshape(*x.shape,3)


def loss(v,x,y):
    same = x[:,:,None]==y[:,None,:]
    return (v.logsumexp(1)-v.masked_fill(~same,-torch.inf).logsumexp(1)).sum(-1).mean()


def check(roots,base,e5,out,spec):
    out.mkdir(exist_ok=False,parents=True)
    cfg = configure(SEED)
    geometry.verify(roots)
    tok=base/'exp_00257/001_corpus'
    extra = new_cases(tok)
    lex = dictionaries(tok,EXTRA)
    gold = literal(extra['y'],lex)
    mask = extra['x'][:,:,None]==gold[:,None,:]
    assert (mask.sum(1)==1).all()
    obs = [('new','names',len(EXTRA),1)]
    row = writer.inputs(roots,'study')
    for k,r in row.items():
        obs.append(('sha',str(k),2,1))
        x = r['x'][:256]
        s = np.random.default_rng(672).standard_normal((*x.shape,3))
        s[::4] = 0
        flat(x,s,*reduce(x,s))
        obs.append(('argmax',str(k),len(x),1))
    w,sel = reduce(extra['x'],mask)
    decoded = flat(extra['x'],mask,w,sel)
    obs.append(('exact','new',len(extra['x']),(decoded==gold).all(1).mean()))
    idx = np.arange(len(gold))
    for name,j in [('correct',idx),('flip',idx^1),('mention',idx^(idx%4>=2))]:
        obs.append(('answer',name,len(idx),(labels(decoded[j],lex)==extra['y']).all(1).mean()))
    x = row[64]['x'][:256]
    unique = features.distinct([x,extra['x'][:256]])
    y = literal(row[64]['y'][:256],dictionaries(tok,panel.NAMES))
    for arm,lookup,_ in features.sources(base,e5,unique,vocabulary(tok)):
        net = Pointer(lookup).cuda()
        z = net(targets(x))
        loss(z,targets(x),targets(y)).backward()
        grad = net.queries.weight.grad
        assert torch.isfinite(grad).all() and grad.norm()>0
        vals = z.detach().cpu().numpy()
        flat(x,vals,*reduce(x,vals))
        obs.append(('valid',arm,len(x),1))
    dump(out/'setup.json',dict(config=cfg,other_names=EXTRA))
    gate(out,spec,obs)


def fit(net,train,lex,study,folder,seed):
    # Independent batches per length with the same sampling stream in every arm.
    rng = np.random.default_rng(seed)
    train = {k:(targets(r['x']),targets(literal(r['y'],lex))) for k,r in train.items()}
    opt = torch.optim.AdamW(net.parameters(),lr=.003,fused=True)
    trace = {}
    for step in range(1,2001):
        k = LENGTHS[rng.integers(4)]
        x,y = train[k]
        idx = torch.randint(len(x),(128,),device='cuda')
        opt.zero_grad(set_to_none=True)
        cost = loss(net(x[idx]),x[idx],y[idx])
        cost.backward()
        opt.step()
        if step in (500,2000):
            trace[step] = dict(last_loss=cost.item(),exact={})
            for k,r in study.items():
                z = infer(net,r['x'])
                hits = (labels(unpack(z[0])[0],lex)==r['y']).all(1)
                trace[step]['exact'][k] = float(hits.mean())
            print(step,trace[step])
    torch.save(net.state_dict(),folder/'pointer.pt')
    dump(folder/'training.json',trace)


@torch.no_grad()
def infer(net,ids):
    # This is a verifier, not an alternative decision path.
    s = np.concatenate([net(targets(v)).cpu().numpy() for v in np.array_split(
        ids,max(1,(len(ids)+2047)//2048))])
    wire,sel = reduce(ids,s)
    flat(ids,s,wire,sel)
    return wire,sel,s


def measure(row,p,sel,ids,s,k,lex):
    y = row['y']
    target = literal(y,lex)
    exact = (p==y).all(1)
    inside = (sel//8 == row['pos'][:,None]).all(1)
    i = np.arange(len(p))
    # A three-field agreement kernel, scoring exact identities including unknowns.
    agree = lambda j: (ids == ids[j]).sum(1)
    sim = agree(i^2)-agree(i^3)
    winner = s.astype('f2')==s.astype('f2').max(1,keepdims=True)
    info = dict(all_inside=int(inside.sum()),right_outside=int((exact&~inside).sum()),
                repeated=int((ids[:,0]==ids[:,2]).sum()),
                correct=int((sim>0).sum()),ties=int((sim==0).sum()),
                match_groups=int((sim>0).reshape(-1,4).all(1).sum()),
                tied_role=int((winner.sum(1)>1).any(1).sum()),
                by_template=[int(exact[row['template']==j].sum()) for j in range(8)])
    if k==8:
        swapped_x = row['x'][i^1]
        changed = unpack(reduce(swapped_x,s)[0])[0]
        assert np.array_equal(changed,np.take_along_axis(swapped_x,sel,axis=1))
        info.update(swap_exact=int((changed==target[:,::-1]).all(1).sum()),
                    swap_same=int((changed==target).all(1).sum()))
        assert info['swap_exact']==int(exact.sum())
    return info


def evaluate(net,study,extra,tok,folder,auditing,predict=infer,new_names=EXTRA):
    rng = np.random.default_rng(SEED)
    scores,details = {},{}
    for k,row in [*study.items(),('new',extra)]:
        n = row['x'].shape[1]
        lex = dictionaries(tok,new_names if k=='new' else panel.NAMES)
        wire,selected,s = predict(net,row['x'])
        ids = unpack(wire)[0]
        # The only sufficient inference artifact is the twelve-byte wire.
        v = labels(ids,lex)
        arms = dict(writer=v,reverse=v[np.arange(len(v))^1],shuffle=v[rng.permutation(len(v))])
        path = folder/('new8.npz' if k=='new' else f'answers{k}.npz')
        exports = dict(**arms,wire=wire,selected=selected.astype('u1'))
        details[k] = measure(row,v,selected,ids,s,n,lex)
        if auditing:
            with np.load(path) as old:
                assert all(np.array_equal(old[a],b) for a,b in exports.items())
        else:
            np.savez(path,**exports)
            scores[str(k)] = {a:stats(row,b,n) for a,b in arms.items()}
            print(k,scores[str(k)]['writer']['all']['exact'],details[k])
    if auditing:
        assert json.loads((folder/'details.json').read_text())=={str(k):v for k,v in details.items()}
    else:
        dump(folder/'extra.json',scores.pop('new'))
        dump(folder/'results.json',scores)
        dump(folder/'details.json',details)
        dump(folder/'decision.json',{a:decision(scores,a) for a in arms})


def run(cmd,roots,base,e5,out,spec):
    if cmd=='check':
        return check(roots,base,e5,out,spec)
    assert cmd in ('fit','audit')
    geometry.verify(roots)
    assert sha(spec)==json.loads((out/'qualification.json').read_text())['spec_sha256']
    configure(SEED)
    tok = base/'exp_00257/001_corpus'
    lex = dictionaries(tok,panel.NAMES)
    extra = new_cases(tok)
    if cmd=='fit':
        np.savez(out/'new8.npz',**extra)
    train,study = [writer.inputs(roots,s) for s in ('train','study')]
    ids = features.distinct([r['x'] for r in (*train.values(),*study.values(),extra)])
    for arm,lookup,signature in features.sources(base,e5,ids,vocabulary(tok)):
        configure(SEED)
        net = Pointer(lookup).cuda()
        folder = out/arm
        print(cmd,arm,len(ids),signature)
        if cmd=='fit':
            folder.mkdir()
            dump(folder/'feature.json',dict(sha=signature,count=len(ids)))
            fit(net,train,lex,study,folder,SEED)
        else:
            assert json.loads((folder/'feature.json').read_text())['sha']==signature
            net.load_state_dict(torch.load(folder/'pointer.pt',map_location='cpu',weights_only=True))
        evaluate(net,study,extra,tok,folder,cmd=='audit')
    if cmd=='audit':
        from .copy_audit import audit
        audit(roots,out,tok)


if __name__=='__main__':
    run(sys.argv[1],*map(Path,sys.argv[2:]))

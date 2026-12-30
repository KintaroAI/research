"""F405. Frozen top-key lookup and sparse continuation reads across stories."""
from pathlib import Path
import sys

import numpy as np
import torch

import bankread_lookup as bank
import bitdepth_wire
import subword_bitdepth as deep
import subword_shortbits as short
import subword_traverse as prior
import subword_twinroots as twin
import traverse_path as path
from subword_common import HERE,bind,digest,load,observations,write
from subword_consequence import frozen_hash
from subword_open import store
from twinroots_path import Twin

SPEC = HERE.parent/'tasks/00393-subword-bankread.json'
MODULES = [*twin.MODULES,'bankread_lookup','subword_bankread','test_subword_bankread','audit405']
eq = np.testing.assert_array_equal


def inputs(f257,f348,f357,f367,f381,f398):
    cfg,pilot,ids,_ = twin.inputs(f257,f348,f357,f367,f381)
    old = load(f398/'setup.json')
    assert all(old[k]==v for k,v in cfg.items())
    record = load(f398/'verified.json')
    assert record==load(f398/'scores.json') and record['setup']==digest(f398/'setup.json')
    assert record['decision']=='success'
    for file,h in record['raw'].items():
        assert digest(f398/file)==h
    cfg.update(bind(f257,SPEC,MODULES))
    cfg['f398'] = digest(f398/'verified.json')
    cfg['endpoints'] = {}
    for name in bank.ARMS:
        base = f381 if name=='Three' else f398
        trace = load(base/'verified.json')['training'][name]
        assert trace['steps']==16384 and trace['reason']=='complete'
        assert digest(base/(name+'.pt'))==trace['weights']
        assert digest(base/(name+'-steps.npz'))==trace['log']
        cfg['endpoints'][name] = trace['weights']
    return cfg,pilot,ids


def models(label,f357,f367,f381,f398):
    single = label=='Three'
    tree = prior.writer(f357,'Three') if single else twin.writer(f367)
    base = f381 if single else f398
    cls = path.Router if single else Twin
    net = cls((torch.empty(4,512),torch.empty(4,512)))
    net.load_state_dict(torch.load(base/(label+'.pt'),map_location='cpu',weights_only=True))
    return tree,net.cuda().eval().requires_grad_(False),base


def local(k,q):
    score = (k.reshape(-1,1,2,128)*q[:,0].reshape(-1,8,1,128)).sum(-1)*20
    return score.cpu().numpy()


def frozen(tree,net):
    return frozen_hash(tree),frozen_hash(net)


def questions(ids):
    return tuple(np.ascontiguousarray(arr.reshape(-1,8)) for arr in prior.split(ids))


def pilot_wire(tree,label,pilot):
    if label=='Three':
        packet = bitdepth_wire.pack(deep.encode(tree,pilot),3)
        decoded = prior.decode(tree,packet)
    else:
        _,packet,_ = short.encode(tree,pilot,'Hybrid')
        decoded = short.choices(tree,packet,'Hybrid').reshape(-1,128)
    return packet.reshape(-1,192),questions(decoded)[1]


def qualify(out,cfg,pilot,folders):
    q,a = questions(pilot)
    literal,words = path.unpack(path.literal(pilot))
    eq(literal.reshape(-1,6),q[:,:6])
    eq(words.reshape(-1,8),a)
    w = bank.WIDTHS[:-1]
    assert max(w)==2*len(pilot)
    example = np.array([[0],[7],[7],[2],[0]])
    first,count = bank.classes(example)
    eq(first,[0,1,1,3,0])
    eq(count,[2,2,2,1,2])
    tied = bank.rank(torch.ones(16,2),torch.ones(4,2),(2,4))
    eq(tied[:,-1,0],np.zeros(16))
    eq(tied[:,-1,1],np.repeat(np.arange(1,5),4))
    checks = {}
    for label in bank.ARMS:
        tree,net,base = models(label,*folders)
        checkpoint = frozen(tree,net)
        wire,all_words = pilot_wire(tree,label,pilot)
        key,query = bank.heads(tree,net,wire,q,label)
        rank = bank.rank(query[:,0],key,w)
        with np.load(base/(label+'-steps.npz')) as z:
            expected = z['16384'].ravel().astype('i8')+np.arange(len(q))//8*8
        eq(rank[:,0,0],expected//4)
        eq(local(key,query).argmax(-1).ravel(),expected//4%2)
        valid = float((rank[:,-1,1]<=16).mean())
        damaged = float((rank[:,-1,2]<=16).mean())
        if label=='Hybrid':
            assert valid-damaged>=.05
        if label!='Shuffled':
            loc,words,_ = bank.open_path(tree,net,wire,label,rank[:,0,0],query)
            eq(loc,expected)
            eq(words,all_words[loc])
        assert frozen(tree,net)==checkpoint
        checks[label] = dict(hit=valid,damaged=damaged,tree=checkpoint[0],reader=checkpoint[1])
        print(label,checks[label],flush=True)
    counts = dict(sources=6,pilot=len(pilot),report=prior.REPORT,literal=len(q),damage=len(q),
                  local=len(q)*3,read=len(q)*2,ties=2)
    cfg.update(qualification=checks,observations=observations(SPEC,{k:(0,v) for k,v in counts.items()}))
    write(out/'setup.json',cfg)


def score(out,ids,checks,folders,verify):
    _,_,f381,_ = folders
    q,a = questions(ids)
    n = len(q)
    address = np.arange(n)
    expected = address//4
    record = np.fromfile(f381/'Literal.bin',dtype='u1').reshape(len(ids),192)
    prefixes,words = path.unpack(record)
    eq(prefixes.reshape(n,6),q[:,:6])
    eq(words.reshape(n,8),a)
    first,occurrences = bank.classes(q)
    prefix,count = bank.classes(prefixes.reshape(n,6))
    unique = occurrences==1
    rows,raw,lookup,hits = {},{},{},{}
    def capture(tag,loc,pred):
        row,joint = bank.measure(loc,pred,q,a,unique)
        rows[tag] = row
        hits[tag] = joint
        print(tag,row,flush=True)
    capture('Literal',prefix,words.reshape(n,8)[prefix])
    capture('Exact',first,a[first])
    for label in bank.ARMS:
        tree,net,base = models(label,*folders)
        checkpoint = frozen(tree,net)
        assert list(checkpoint)==[checks[label]['tree'],checks[label]['reader']]
        name = 'Three' if label=='Three' else 'Hybrid'
        wire = np.fromfile(base/(name+'.bin'),dtype='u1').reshape(len(ids),192)
        key,query = bank.heads(tree,net,wire,q,label)
        ranks = bank.rank(query[:,0],key,bank.WIDTHS)
        with np.load(base/(label+'.npz')) as z:
            matrix = z['matrix']
            eq(local(key,query),matrix[:,:,0])
            eq(ranks[:,0,0],z['address1'].ravel()//4+address//8*2)
        data = dict(key=key.cpu().numpy(),query=query[:,0].contiguous().cpu().numpy(),ranks=ranks)
        lookup[label] = bank.lookup(ranks,bank.WIDTHS,unique)
        hits[label+'16'] = ranks[:,-1,1]<=16
        hits[label+'Bad16'] = ranks[:,-1,2]<=16
        print(label,lookup[label][str(max(bank.WIDTHS))],flush=True)
        if label!='Shuffled':
            with np.load(base/(name+'-audit.npz')) as z:
                all_words = questions(z['pred'])[1]
            capture(label+'Direct',address,all_words)
            winner = ranks[:,-1,0].astype('i8')
            options = (winner,(winner+len(key)//2)%len(key),expected)
            for kind,chosen in zip(bank.READS,options,strict=True):
                loc,pred,log = bank.open_path(tree,net,wire,label,chosen,query)
                eq(loc//4,chosen)
                eq(pred,all_words[loc])
                data[kind+'Address'],data[kind+'Words'],data[kind+'Scores'] = loc,pred,log
                if kind=='GivenHalf':
                    # Audit both turns against the original full table, for these same cues.
                    check = matrix.reshape(n,7,2)[address,1+expected%2]
                    eq(log[:,0],check)
                    eq(log[:,1],matrix.reshape(n,7,2)[address,3+(loc//2)%4])
                capture(label+kind,loc,pred)
        assert frozen(tree,net)==checkpoint
        raw[label+'.npz'] = store(out,label,data,verify)
    return dict(rows=rows,raw=raw,lookup=lookup,queries=n,unique=int(unique.sum()),
                distinct=len(np.unique(first)),prefix_unique=int((count==1).sum()),prefixes=len(np.unique(prefix)),
                **bank.compare(hits,rows['HybridDirect']['joint']))


@torch.no_grad()
def run(mode,out,*folders):
    torch.set_float32_matmul_precision('highest')
    cfg,pilot,ids = inputs(*folders)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return qualify(out,cfg,pilot,folders[2:])
    verify = mode=='verify'
    if not verify:
        assert {f.name for f in out.iterdir()}=={'setup.json'}
    prior_cfg = load(out/'setup.json')
    check = prior_cfg.pop('qualification')
    assert prior_cfg.pop('observations') and cfg==prior_cfg
    summary = score(out,ids,check,folders[2:],verify)
    result = dict(setup=digest(out/'setup.json'),**summary)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F405',result['decision'],result['checks'],result['paired'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9 and sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))

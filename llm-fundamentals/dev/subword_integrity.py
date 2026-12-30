"""F292. Paired vocabulary checks before and after recursive training."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
import tokenizers

import integrity_panel as bench
from subword_common import HERE,bind,digest,load,observations,write,fingerprint
from subword_codec import Codec,payload,restore
from subword_tree import Tree
from subword_depth import Deep

SPEC = HERE.parent/'tasks/00280-subword-integrity.json'
MODULES = ['subword_codec','subword_tree','subword_depth','subword_integrity','integrity_panel',
           'audit259','audit263','audit279','audit292','test_subword_integrity']
BATCH = 256


def inputs(f257,f259,f263,f279):
    meta = bind(f257,SPEC,MODULES)
    assert '3090' in meta['device']
    meta['tokenizers'] = tokenizers.__version__
    for n,path in ((259,f259),(263,f263),(279,f279)):
        rec,cfg = load(path/'verified.json'),load(path/'setup.json')
        assert rec==load(path/'scores.json') and rec['setup']==digest(path/'setup.json')
        assert cfg['f257']==meta['f257']
        if n!=259:
            key = 'f259' if n==263 else 'f263'
            assert cfg[key]==meta[key]
        for k,h in cfg['code'].items():
            if k in meta['code']:
                assert h==meta['code'][k]
        for arm in (('Mean',) if n==279 else ('Mean','Vector')):
            info = rec['training'] if n==279 else rec['updates'][arm]
            file,h = ('Trained',rec['raw']['Trained']) if n==279 else (arm,info['raw'])
            assert digest(path/(file+'.npz'))==h and digest(path/(arm+'.pt'))==info['weights']
        meta['f'+str(n)] = digest(path/'verified.json')
    return meta,bench.sources(f257)


def reader(label,f259,f263,f279):
    tag,arm = label[:4],label[4:]
    path = {'F259':f259,'F263':f263,'F279':f279}[tag]
    model = Deep() if tag=='F279' else Tree(arm) if tag=='F263' else Codec(arm)
    model.load_state_dict(torch.load(path/(arm+'.pt'),map_location='cpu',weights_only=True))
    archive = path/(('Trained' if tag=='F279' else arm)+'.npz')
    return model.cuda().eval().requires_grad_(False),archive


@torch.no_grad()
def packets(model,rows,depth):
    x = torch.as_tensor(rows.reshape(-1,8),dtype=torch.long,device='cuda')
    assert len(x)%BATCH==0
    output = [[] for _ in range(depth+1)]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for chunk in x.split(BATCH):
            v = model.encode(chunk)
            output[0].append(v)
            for level in range(1,depth+1):
                v = model.merge(v,level)
                output[level].append(v)
    return [payload(torch.cat(items).cpu().numpy()) for items in output]


def ranks(scores,truth):
    top,chosen = scores.max(-1)
    wanted = scores.gather(1,truth[:,None])
    rank = (scores>wanted).sum(-1)+1
    count = (scores==wanted).sum(-1)
    return torch.stack((chosen,rank,count),1),torch.stack((top,scores.amin(-1),wanted[:,0]),1)


@torch.no_grad()
def open_packets(model,wire,d,targets=None):
    """Decode only persisted bytes. Targets enter reductions after all logits are computed."""
    assert np.isfinite(wire.view('<f2')).all()
    packets = restore(wire,'cuda')
    batch = BATCH>>d
    assert len(packets)%batch==0
    output,limits = [],[]
    if targets is not None:
        assert d==0 and len(targets)==len(wire)
        t = torch.as_tensor(targets,dtype=torch.long,device='cuda')
        j = torch.arange(BATCH,device='cuda')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for i,chunk in enumerate(packets.split(batch)):
            if d:
                logits = model.descend(chunk,d)[0]
            else:
                logits = model.read(chunk)
            if targets is not None:
                result,limit = ranks(logits[j,j%8],t[i*BATCH:(i+1)*BATCH])
            else:
                result = logits.argmax(-1).reshape(batch,8<<d)
                limit = torch.stack([logits.amin(),logits.amax()])[None,:]
            output.append(result)
            limits.append(limit)
    assert torch.isfinite(torch.cat(limits)).all()
    return torch.cat(output).cpu().numpy().astype('<u2')


def controls(panel):
    x = bench.markers(panel['seeds']).reshape(10000,4,8,8)
    assert np.all(x[:,:,np.arange(8),np.arange(8)]==bench.IDS[:,None,None])
    for pos in range(8):
        others = np.arange(8)!=pos
        assert np.all(x[:,:,pos,:][:,:,others]==panel['seeds'][:,others])
    a = torch.eye(8)
    t = torch.arange(8)
    assert torch.equal(ranks(a,t)[0][:,0],t)
    assert torch.all(ranks(a*0,t)[0][:,2]==8)
    assert torch.all(ranks(a.roll(1,0),t)[0][:,1]==2)
    for h in (0,7):
        assert np.all(x[:,:,h,h]==bench.IDS[:,None])
    v = bench.bands(panel['freq'],panel['actors'])
    assert np.all(sum(v[k] for k in ('unused','few','hundreds','thousands','common'))==1)
    assert int(v['primary'].sum())==5281 and not v['primary'][8281]
    row = dict(ids=5281,lost=27,gained=1,represented=20,confirmed=10)
    assert bench.verdict(row)=='success'
    for changes in (dict(lost=26),dict(gained=27),dict(confirmed=9)):
        assert bench.verdict({**row,**changes})=='negative'
    assert bench.verdict(dict(row,represented=19))=='inconclusive'


@torch.no_grad()
def replay(model,path,label):
    full = label=='F279Mean'
    with np.load(path) as archive:
        ids = archive['ids'].reshape(-1,8)[:BATCH].copy()
        saved = archive['pred']
        ref = saved[0].reshape(-1,8)[:BATCH] if 'wire' in archive else saved[0,0].reshape(-1,8)[:BATCH]
        original = archive['wire' if 'wire' in archive else 'wire0'][:BATCH]
        depth = 5 if full else 0
        bank = packets(model,ids,depth)
        changed = ids.copy()
        changed[-1] = (changed[-1]+1)%10000
        damaged = packets(model,changed,depth)
        for x,y in zip(bank,damaged,strict=True):
            np.testing.assert_array_equal(x[:-1],y[:-1])
            assert not np.array_equal(x[-1],y[-1])
        ids.fill(0)
        for d,wire in enumerate(bank):
            decoded = open_packets(model,wire,d)
            donor = open_packets(model,wire[::-1].copy(),d)
            np.testing.assert_array_equal(decoded,donor[::-1])
            if full:
                np.testing.assert_array_equal(archive[f'wire{d}'][:len(wire)],wire)
                np.testing.assert_array_equal(saved[d,0,:8].reshape(decoded.shape),decoded)
        leaf = open_packets(model,bank[0],0)
        markers = np.arange(BATCH)%8
        goals = archive['ids'].reshape(-1,8)[:BATCH]
        observed = open_packets(model,bank[0],0,goals[np.arange(BATCH),markers])
        np.testing.assert_array_equal(observed[:,0],leaf[np.arange(BATCH),markers])
        assert (observed[:,1:]>=1).all()
    m = model.base
    assert m.table.weight.shape==(14098,256)
    h = m.table.weight[:2].detach()
    torch.testing.assert_close(m.read(h),h@m.table.weight[:10000].T)
    stats = dict(accuracy=float((leaf==goals).mean()),agreement=float((leaf==ref).mean()),
                 different_packets=int((bank[0]!=original).any(1).sum()))
    assert stats['accuracy']>=.95 and stats['agreement']>=.99
    if not label.startswith('F263'):
        assert stats['agreement']==1 and stats['different_packets']==0
    return stats


def trial(model,seeds):
    """Serialize in chunks to cap peak memory. Hash all packet bytes in ID order."""
    from hashlib import sha256
    inputs = bench.markers(seeds)
    targets = np.repeat(bench.IDS,32)
    messages = sha256()
    scores = []
    sample = []
    step = 128*BATCH
    for start in range(0,len(inputs),step):
        ids = inputs[start:start+step]
        wire, = packets(model,ids,0)
        messages.update(wire)
        ids.fill(0)
        if not start:
            sample.append(wire[:BATCH].copy())
        scores.append(open_packets(model,wire,0,targets[start:start+step]))
    chosen,rank,ties = np.concatenate(scores).reshape(10000,4,8,3).transpose(3,0,1,2)
    return dict(pred=chosen,rank=rank,ties=ties,probe_sample=sample[0]),messages.hexdigest()


def natural(model,panel,depth):
    rows = panel['rows']
    padded = np.pad(rows,((0,-len(rows)%8),(0,0)),mode='edge')
    bank = packets(model,padded,depth)
    padded.fill(0)
    result,signatures,examples = [],[],{}
    for d,wire in enumerate(bank):
        signatures.append(fingerprint(wire))
        examples[f'wire{d}'] = wire[:BATCH>>d].copy()
        words = open_packets(model,wire,d).ravel()
        result.append(words[panel['offset']])
    return dict(natural=np.stack(result),**examples),signatures


def store(out,name,data,verify):
    path = out/(name+'.npz')
    if verify:
        with np.load(path) as saved:
            assert set(saved)==set(data)
            for k,v in data.items():
                np.testing.assert_array_equal(v,saved[k])
    else:
        with path.open('xb') as file:
            np.savez(file,**data)
    return digest(path)


def main(mode,out,f257,f259,f263,f279):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    meta,panel = inputs(f257,f259,f263,f279)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        controls(panel)
        meta['archive'] = {n:replay(*reader(n,f259,f263,f279),n) for n in bench.READERS}
        counts = dict(sources=3,panel=320000,natural=7808,known=4,archive=5,
                      permutation=5,counts=5,boundaries=3,embeddings=10000)
        meta['observations'] = observations(SPEC,{k:(0,v) for k,v in counts.items()})
        print(meta['archive'])
        return write(out/'setup.json',meta)
    prior = load(out/'setup.json')
    assert prior.pop('observations') and prior.pop('archive') and meta==prior
    verify = mode=='verify'
    raw = dict(panel=store(out,'panel',panel,verify))
    banks,hashes,arms,tables = {},{},{},{}
    for name,depth in bench.READERS.items():
        model,_ = reader(name,f259,f263,f279)
        records,probe = trial(model,panel['seeds'])
        observed,nat = natural(model,panel,depth)
        data = banks[name] = dict(**records,**observed)
        raw[name] = store(out,name,data,verify)
        hashes[name] = dict(probe=probe,natural=nat)
        arms[name] = bench.overview(panel,data)
        tables[name] = model.base.table.weight[:10000].cpu().numpy()
        primary = arms[name]['primary']
        print(name,'missed',primary['missed'],'natural',[x['accuracy'] for x in primary['natural']],flush=True)
        del model
    pairs = {k:bench.paired(panel,banks[a],banks[b],tables[a],tables[b])
             for k,(a,b) in bench.CHAINS.items()}
    examples = bench.examples(f257,panel,banks,pairs)
    result = dict(setup=digest(out/'setup.json'),arms=arms,paired=pairs,raw=raw,packets=hashes,
                  examples=examples,decision=pairs['Mean']['decision'])
    print(result['decision'],pairs['Mean']['primary']['lost'],flush=True)
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    main(sys.argv[1],*map(Path,sys.argv[2:]))

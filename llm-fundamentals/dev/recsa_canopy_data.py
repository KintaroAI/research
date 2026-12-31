"""F540. Recover open training windows, protect test membership and freeze F370."""
import numpy as np
import torch
from subword_common import stream,vector
from recsa_mentions import separators
from timefold_index import unit,combine
from indexbatch_tree import build
import offset_model

TRAIN=49152
HOLD=6144
SIZE=3072
eq=np.testing.assert_array_equal


def offsets(f257,lex,excluded):
    seq=stream(f257,'train')
    x,y=excluded
    seen=set(map(bytes,x))
    recent=set(map(bytes,y))
    rng=np.random.default_rng(5401)
    selected=[]
    for lo,hi,count in [(0,300_000_000,TRAIN),(300_000_000,len(seq),HOLD)]:
        found=0
        for a in range(lo,hi,10_000_000):
            starts=separators(seq[a:min(a+10_000_000,hi)],lex)+a
            d=np.diff(starts)
            ok=d>=324
            positions=starts[:-1][ok]+rng.integers(2,d[ok]-321)
            for i in positions:
                first=bytes(seq[i:i+128])
                second=bytes(seq[i+224:i+320])
                if first in seen or second in recent:
                    continue
                selected.append(i)
                seen.add(first)
                recent.add(second)
                found+=1
                if found==count:
                    break
            if found==count:
                break
        assert found==count,(lo,found,count)
    return np.array(selected)


def schedule():
    rng=np.random.default_rng(5402)
    blocks=[]
    for _ in range(4):
        blocks.append(rng.permutation(TRAIN).reshape(-1,SIZE))
    blocks.append((TRAIN+rng.permutation(HOLD)).reshape(-1,SIZE))
    banks=np.tile(np.arange(64), (128,1))
    rng.permuted(banks,axis=1,out=banks)
    indices=np.stack([rng.choice(SIZE,128,replace=False) for _ in range(8192)])
    return dict(shuffle=np.vstack(blocks).astype('i4'),timeline=banks.ravel().astype('i4'),queries=indices.astype('i4'))


@torch.no_grad()
def encode(model,seq):
    return offset_model.encode(model,torch.as_tensor(seq.astype('i8'),device='cuda'))


def prepare(files,mc,qualify):
    with np.load(files[478]/'sources.npz') as f:
        active,fill=f['active'],f['fill']
    with np.load(files[441]/'pairs.npz') as f:
        lex={k:f[k] for k in ('start','end','both')}
    r=schedule()
    i=r['offsets']=offsets(files[257],lex,(np.vstack([active[:,:128],fill]),active[:,224:320]))
    seq=stream(files[257],'train')
    x=seq[i[:,None]+np.arange(320)]
    state=torch.load(files[370]/'Random-4096.pt',map_location='cpu',weights_only=True)
    m=offset_model.fresh(state)
    m.load_state_dict(state)
    m.cuda().eval().requires_grad_(False)
    frozen=vector(m)
    if qualify:
        for n,(p,y,ask) in enumerate(mc):
            eq(encode(m,active[ask,224:320]),p['v'])
            take=y>=0
            eq(encode(m,active[ask[take],:64]),p['earlier'][y[take]])
            eq(encode(m,active[ask[take],64:128]),p['anchor'][y[take]])
    k=r['keys']=combine(encode(m,x[:,64:128]),encode(m,x[:,:64]))
    v=r['v']=encode(m,x[:,224:320])
    assert torch.equal(frozen,vector(m))
    layouts=[]
    for row in r['shuffle']:
        layout,_=build(k[row],'cpu',5)
        layouts.append(row[layout.ravel()])
    order=r['groups']=np.stack(layouts)
    eq(np.sort(order,1),np.sort(r['shuffle'],1))
    keys=unit(k)[order].astype('f')
    questions=unit(v)[order].astype('f')
    return r,[torch.tensor(z,device='cuda') for z in (keys,questions)]

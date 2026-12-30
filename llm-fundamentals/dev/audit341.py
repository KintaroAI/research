"""F341. Independent CPU recount of publication, level routing, scores and the decision."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from audit257 import load,digest
from audit327 import interval
from audit339 import unpack,votes

SIZES=[49152,24576,12288,6144,3072,1536,768,384,384]
WIDTHS=('8','16','32')
EQ=np.testing.assert_array_equal
CLOSE=np.testing.assert_allclose


def publications(packet,events,summary,join):
    """Every interval of aligned power-of-two batches must occur once."""
    pending=set()
    pinned=set()
    used={}
    online={}
    blocks=[]
    emitted=0
    for i in range(1,257):
        end=384*i
        for height in range(9):
            if i%(1<<height):
                break
            n=384<<height
            start=end-n
            r=events[emitted]
            emitted+=1
            assert (r['batch'],r['start'],r['n'])==(i,start,n)
            assert r['packets']==sha256(packet[start:end]).hexdigest()
            k=r['key']
            assert k not in used and len(bytes.fromhex(k))==32
            if height:
                a,b=online.pop((start,n//2)),online.pop((start+n//2,n//2))
                assert r['parents']==[a,b]
            else:
                assert not r['parents']
                blocks.append(k)
            used[k]=6160 if height and join else n*4+(n//3*2-2)*1024+4096
            assert r['written']==used[k]
            online[(start,n)]=k
            pending.add(k)
            assert r['peak']==sum(used[j] for j in pending|pinned)
            if height and not join:
                pending.remove(a)
                pending.remove(b)
            assert r['live']==sum(used[j] for j in pending)
            if i==256 and not height:
                pinned=pending.copy()
                assert [size for _,size in sorted(online)]==SIZES
    assert len(events)==emitted==511 and list(online)==[(0,98304)]
    for tag,part in [('before',events[:503]),('pending',events[503:]),('complete',events)]:
        grouped=[v['n'] for v in part if not join or v['n']==384]
        published=[v['written'] for v in part]
        assert summary[tag]==dict(
            events=len(part),merges=sum(v['n']>384 for v in part),encoded=sum(grouped),
            partitions=sum(grouped)//3-len(grouped),
            projections=sum(int(7*n*np.log2(n//3)) for n in grouped),
            written=sum(published),peak=max(v['peak'] for v in part),
            largest=max(published),live=part[-1]['live'])
    return blocks


def split(z,sizes,bank,compressed=False):
    """Walk descendant sums from the terminals. Each row is indexed by its first leaf."""
    slots=z['slots']
    assert z['sizes'].tolist()==sizes and slots.shape==(32768,3) and slots.dtype==np.int32
    assert z['packed'].dtype==(np.uint8 if compressed else np.float16)
    sums=bank[slots].sum(1)
    got=0
    layers=[]
    for d in range(15):
        nch=sum(n//(3<<d) for n in sizes if n>(3<<d))
        if not nch:
            break
        block=z['packed'][got:got+nch]
        if not compressed:
            u=sums[:nch]
            unit=u/np.maximum(1e-30,np.linalg.norm(u,axis=1,keepdims=True))
            CLOSE(block,unit,atol=.0005,rtol=0)
        layers.append(block)
        sums=sums[:nch].reshape(-1,2,512).sum(1)
        got+=nch
    assert got==len(z['packed'])==65536-2*len(sizes)
    start=0
    for n in sizes:
        EQ(np.sort(slots.ravel()[start:start+n]),np.arange(start,start+n))
        start+=n
    return layers


def descend(q,sizes,layers,slots,paths,b,compressed):
    # Store the first covered source position in the routing order. Split at half the span.
    trace=paths['visits'+str(b)]
    last=np.zeros((len(q),0),int)
    visits=[]
    offsets=np.cumsum([0]+sizes[:-1])
    for d in reversed(range(len(layers))):
        span=3<<d
        add=offsets[np.array(sizes)==span*2]
        starts=np.hstack((last,np.tile(add,(len(q),1))))
        child=np.repeat(starts,2,axis=1)
        child[:,1::2]+=span
        index=child//span
        EQ(trace[:,sum(visits):sum(visits)+index.shape[1]],index+(32768>>d))
        visits.append(index.shape[1])
        value=np.empty(index.shape)
        for i in range(0,len(q),32):
            sl=slice(i,i+32)
            vectors=layers[d][index[sl]]
            if compressed:
                signs=np.unpackbits(vectors,axis=-1,bitorder='little')
                vectors=(2.*signs-1)/np.sqrt(512)
            value[sl]=np.einsum('ij,ikj->ik',q[sl],vectors)
        last=np.take_along_axis(child,(-value).argsort(axis=1,kind='stable')[:,:b],axis=1)
    k=3*b
    total=sum(visits)
    assert total==trace.shape[1] and total<=2*b*len(layers)+2*len(sizes)
    selected=slots[last//3].reshape(len(q),k)
    EQ(selected,paths['leaves'+str(b)])
    assert np.all(np.diff(np.sort(selected,axis=1),axis=1)>0)
    cost=dict(layers=visits,internal=total,leaves=k,total=total+k,
              messages=(64 if compressed else 1024)*total+48*k,order=4*k,dictionary=1024*k)
    return selected,cost


def read(out,ref,q,bank,result):
    picked={}
    for name,views in result['views'].items():
        compressed=name=='RegroupSigns'
        sizes=SIZES if name in ('Join','Regroup','RegroupSigns') else [98304]
        if name in ('Grouped','Order'):
            z=dict(np.load(ref/(name+'98304.npz')))
            layers=[z['summary'][j-2:2*j-2] for j in [32768>>i for i in range(15)]]
            paths=z
            slots=z['layout']
        else:
            z=dict(np.load(out/(name+'.npz')))
            slots=z['slots']
            layers=split(z,sizes,bank,compressed)
            paths=dict(np.load(out/(name+'-paths.npz')))
            if name=='CompleteRegroup':
                f=np.load(ref/'Grouped98304.npz')
                EQ(f['layout'],slots)
                EQ(f['summary'],np.vstack(layers[::-1]))
                for key in paths:
                    EQ(paths[key],f[key])
            if name=='Join':
                completed=np.load(out/'CompleteJoin.npz')
                EQ(slots,completed['slots'])
                for i,x in enumerate(slots.reshape(256,384)):
                    EQ(np.sort(x),np.arange(i*384,(i+1)*384))
                for d,arr in enumerate(layers):
                    pos=65536-(65536>>d)
                    EQ(arr,completed['packed'][pos:pos+len(arr)])
            if compressed:
                other=np.load(out/'Regroup.npz')
                EQ(slots,other['slots'])
                EQ(np.unpackbits(z['packed'],axis=1,bitorder='little'),other['packed']>=0)
        for u in WIDTHS:
            found,cost=descend(q,sizes,layers,slots,paths,int(u),compressed)
            assert views[u]['cost']==cost
            picked[name,u]=(found,paths['scores'+u])
        print('Checked',name,'paths',flush=True)
    return picked


def recount(root,q,bank,picked,result):
    panel=np.load(root/'exp_00328/001_fresh/panel.npz')
    wanted=np.take_along_axis(panel['ids'],panel['pos'][...,None],axis=3).reshape(-1)
    group=np.full(10000,-1)
    group[panel['markers']]=np.arange(8)[:,None]
    EQ(group[wanted],np.arange(len(q))%8)
    text=np.fromfile(root/'exp_00257/001_corpus/report.bin','<u2',count=98304*16).reshape(98304,16)
    segment=np.repeat(np.arange(len(SIZES)),SIZES)
    mass=np.zeros(len(SIZES))
    per={k:np.zeros((768,3)) for k in picked}
    hits={k:np.zeros(len(SIZES)) for k in picked}
    for i in range(0,len(q),32):
        sl=slice(i,i+32)
        dense=q[sl]@bank.T
        exact=votes(dense)
        mass+=np.bincount(segment,weights=exact.sum(0))
        for k,(ids,values) in picked.items():
            idx=np.arange(len(dense))[:,None],ids[sl]
            raw=dense[idx]
            CLOSE(raw,values[sl],atol=1e-11,rtol=0)
            returned=votes(raw)
            recovered=np.minimum(exact[idx],returned)
            hits[k]+=np.bincount(segment[ids[sl]].ravel(),weights=recovered.ravel(),minlength=9)
            words=text[ids[sl]]
            lit=np.any(words==wanted[sl,None,None],axis=2)
            family=np.any(group[words]==group[wanted[sl,None,None]],axis=2)&~lit
            per[k][sl,0]=recovered.sum(1)/10
            per[k][sl,1]=(returned*lit).sum(1)/10
            per[k][sl,2]=(returned*family).sum(1)/10
    CLOSE(result['mass'],mass)
    assert abs(mass.sum()-7680)<1e-8
    for (name,u),x in per.items():
        v=result['views'][name][u]
        interval(x[:,0].reshape(48,16),v)
        CLOSE(v['recovered'],hits[name,u],atol=1e-9)
        CLOSE(v['fraction'],hits[name,u]/mass)
        CLOSE(x.mean(0),[v['estimate'],v['literal'],v['related']])
        CLOSE(x[:,0].reshape(96,8).mean(0),v['groups'])
    retained=per['Regroup','16'][:,0]
    control=per['Grouped','16'][:,0]
    margins=[retained-.9*control,retained-per['Join','16'][:,0],retained-per['Order','16'][:,0]]
    low=[interval(x.reshape(48,16),result['gaps'][k])
         for k,x in zip(('retained','joined','ordered'),margins)]
    assert result['fair'] and result['views']['Regroup']['16']['cost']['total']==430<.01*98304
    CLOSE(result['ratio'],retained.mean()/control.mean())
    def passes(vals):
        return vals[0]>=-1e-12 and min(vals[1:])>0
    assert result['point']==passes([x.mean() for x in margins]) and result['bounds']==passes(low)
    expected='negative' if not result['point'] else 'success' if result['bounds'] else 'inconclusive'
    assert result['decision']==expected


def main(out,root):
    cfg=load(out/'setup.json')
    result=load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    for name,value in cfg['code'].items():
        assert digest(Path(__file__).with_name(name+'.py'))==value
    for key,h in result['raw'].items():
        assert digest(out/(key+'.npz'))==h
    ref=root/'exp_00339/001_indexscale'
    assert digest(ref/'verified.json')==cfg['f339']
    for item in ('messages','Order98304','Grouped98304'):
        assert digest(ref/(item+'.npz'))==load(ref/'verified.json')['raw'][item]
    packet=np.load(ref/'messages.npz')['codes']
    source=np.load(root/'exp_00331/001_neighborhood/messages.npz')['Fit'][:768]
    table=np.fromfile(root/'exp_00286/001_keyrate/Synopsis-Fit384-dict.f16','<f2').reshape(32,4096,16)
    for a,key in [(packet,'packets'),(source,'queries'),(table,'book')]:
        assert sha256(np.ascontiguousarray(a)).hexdigest()==cfg[key]
    a,b=[publications(packet,result['history'][k],result['publication'][k],k=='Join')
         for k in ('Join','Regroup')]
    assert a==b and len(set(a))==256
    q=unpack(source,table)
    bank=unpack(packet,table)
    picked=read(out,ref,q,bank,result)
    assert len(picked)==21
    recount(root,q,bank,picked,result)
    print('Checked publications, scores, chronology, proxies and intervals',result['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))

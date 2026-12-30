"""F338. Independent bit-level reader, complete score oracle and trace recount."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
from audit336 import close,sources,clustered,check_tree,weights,stats,BEAMS,VISITED,DRAWS

SIZES={'Half':1024,'Fit3':3,'Fit12':12,'Fit48':48,'Sign3':3,'Sign12':12,
       'Sign48':48,'Q64':64,'Q128':128,'Q192':192}
CANDIDATES=[k for k in SIZES if k!='Half']
ROW=np.arange(384)[:,None]


def codes(wire,bits,number):
    assert bits*number==8*wire.shape[1]
    result=np.empty((len(wire),number),dtype=int)
    for j,data in enumerate(wire):
        value=int.from_bytes(data,'little')
        result[j]=[(value>>(k*bits))&((1<<bits)-1) for k in range(number)]
    return result


def unit(x):
    return x/np.sqrt((x*x).sum(1))[:,None]


def validate_packet(wire,kind,nodes,query,books,projection):
    b=SIZES[kind]
    assert wire.shape==(254,b)
    y=unit(nodes.astype(float))
    if kind=='Half':
        matrix=np.frombuffer(wire.tobytes(),dtype='<f2').reshape(254,512)
        np.testing.assert_array_equal(matrix,nodes)
    elif kind.startswith('Fit'):
        fields=b*2//3
        received=codes(wire,12,fields)
        blocks=y.reshape(254,fields,-1)
        dictionary=books[b]
        for j,field in enumerate(dictionary):
            d=field.astype(float)
            distance=(d*d).sum(1)-2*(blocks[:,j]@d.T)
            np.testing.assert_array_equal(received[:,j],np.argmin(distance,axis=1))
        matrix=unit(dictionary[np.arange(fields),received].reshape(254,512).astype(float))
    elif kind.startswith('Sign'):
        raw=projection[:,:8*b]
        actual=codes(wire,1,8*b)
        np.testing.assert_array_equal(actual,y@raw>=0)
        # Sign agreement count recovered by a signed dot product.
        q=np.where(query@raw>=0,1.,-1.)
        return (q@(2*actual-1).T+8*b)/2
    else:
        raw=codes(wire,b//64,512)
        levels=np.abs(y)*np.sqrt(512)
        expected=(y>=0).astype(int)
        for cutoff in {64:(),128:(1.,),192:(.75,1.5,2.25)}[b]:
            expected+=2*(levels>=cutoff)
        np.testing.assert_array_equal(raw,expected)
        matrix=unit((2*(raw//2)+1)*np.where(raw&1,1.,-1.))
    return np.einsum('ik,jk->ij',query,matrix)


def replay(h,leaves,b,n,trace):
    active=np.ones((384,1),int)
    seen=[]
    for depth in range(1,8):
        nodes=np.repeat(active,2,axis=1)*2
        nodes[:,1::2]+=1
        assert nodes.min()>=2**depth and nodes.max()<2**(depth+1)
        values=h[ROW,nodes-2]
        keep=np.argsort(-values,axis=1,kind='stable')[:,:b]
        seen.append(nodes)
        active=nodes[ROW,keep]
    visits=np.column_stack(seen)
    assert visits.shape==(384,n)
    assert np.all(np.diff(np.sort(visits,axis=1),axis=1)>0)
    np.testing.assert_array_equal(visits,trace['visits'+str(b)])
    selected=leaves[active-128].reshape(384,b*3)
    assert np.all(np.diff(np.sort(selected,axis=1),axis=1)>0)
    np.testing.assert_array_equal(selected,trace['ids'+str(b)])
    return selected


def check_budget(record,kind,b,n):
    width=SIZES[kind]
    leaf=3*b
    fit=kind.startswith('Fit')
    sign=kind.startswith('Sign')
    payload=n*width+leaf*48
    costs=record['costs'][str(b)][kind]
    book=1024*(leaf+n*int(fit))
    extra=4*1024*1024 if kind in ('Fit3','Fit12') else 0
    projection=width*8*512 if sign else 0
    assert costs==dict(width=width,internal=n,leaf=leaf,scores=n+leaf,payload=payload,
                       storage=19200+254*width,dictionary_entries=32*leaf+(2*width*n//3 if fit else 0),
                       dictionary_bytes=book,combined=payload+book,extra_book=extra,
                       leaf_order_reads=leaf*2,combined_projection=payload+book+projection*4,
                       projection_bytes=projection*4,projection_terms=projection,
                       sign_bits=n*width*8 if sign else 0,vector_terms=512*(leaf+(0 if sign else n)))


def check_scan(out,j,query,bank,leaves,table,record):
    values=codes(leaves,12,32)
    distinct=[np.unique(v) for v in values.T]
    total=sum(map(len,distinct))
    np.testing.assert_array_equal(np.fromfile(out/f'occupied{j}.u16',dtype='<u2'),np.concatenate(distinct))
    np.testing.assert_array_equal(np.fromfile(out/f'offsets{j}.u16',dtype='<u2'),
                                  np.cumsum([0]+[len(v) for v in distinct]))
    assert record['offsets']==66 and record['active']==[len(v) for v in distinct]
    for tag,m in [('dense',131072),('occupied',total)]:
        assert record[tag]==dict(entries=m,payload=18432,extra_ids=m*2 if tag=='occupied' else 0,
                                 projected_coordinates=m*16,dictionary_bytes=m*32,norm_bytes=m*8,
                                 reads=24576,read_bytes=196608)
    # A third computation uses sorted occupied rows and direct indexing of their local IDs.
    result=np.zeros((384,384))
    norms=np.zeros(384)
    for i,used in enumerate(distinct):
        x=table[i,used].astype(float)
        indices=np.searchsorted(used,values[:,i])
        projections=np.einsum('ij,kj->ik',query[:,16*i:16*i+16],x)
        result+=projections[:,indices]
        norms+=(x*x).sum(1)[indices]
    close(result/np.sqrt(norms),query@bank.T)


def decision(record,rows):
    cut=.05/27
    assert record['tail']==cut
    passed=[]
    point_ok=False
    recall,precision=rows['Half'].T
    for kind in CANDIDATES:
        test=record['tests'][kind]
        r,p=rows[kind].T
        close(r.mean()/recall.mean(),test['fraction'])
        close((p-precision).mean(),test['precision_change'])
        assert test['dictionary_over']==(record['costs']['8'][kind]['combined']>411648)
        ok=low=78*SIZES[kind]+1152<18432
        for k,gap in (('recall',r-.9*recall),('minimum',p-precision+.03),('maximum',precision-p+.03)):
            stat=test['margins'][k]
            stats(gap,stat)
            group=gap.reshape(48,16).mean(1)
            lower=np.quantile(group[DRAWS].mean(1),cut)
            close(stat['lower'],lower)
            ok=ok and gap.mean()>=-1e-12
            low=low and lower>=-1e-12
        assert ok==test['point'] and (ok and low)==test['bounds']
        point_ok=point_ok or ok
        if ok and low:
            passed.append((SIZES[kind],-r.mean(),kind))
    winner=sorted(passed)[0][2] if passed else None
    assert record['winner']==winner
    assert record['decision']==('success' if winner else 'inconclusive' if point_ok else 'negative')


def main(out,root):
    setup,r=load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and r['setup']==digest(out/'setup.json')
    for name,h in setup['code'].items():
        assert digest(Path(__file__).with_name(name+'.py'))==h
    for name,h in setup['files'].items():
        assert digest(out/name)==h
    assert r['scan']==setup['scans']
    x,labels,sides,truth=sources(root,setup)
    close(r['flat'],truth.mean())
    folder=root/'exp_00286/001_keyrate'
    dictionary=load(folder/'verified.json')['raw']
    books={}
    for b in (3,12,48):
        name=f'Synopsis-Fit{8*b}-dict.f16'
        assert digest(folder/name)==dictionary[name]
        books[b]=np.fromfile(folder/name,dtype='<f2').reshape(2*b//3,4096,-1)
    projection=np.random.default_rng(2864).standard_normal((512,384)).astype('f4').astype(float)
    path=root/'exp_00336/001_beam'
    assert digest(path/'verified.json')==setup['f336']
    reference=load(path/'verified.json')
    for k,h in reference['raw'].items():
        assert digest(path/(k+'.npz'))==h
    for k,h in r['raw'].items():
        assert digest(out/(k+'.npz'))==h
    rows={b:{arm:np.full((768,2),np.nan) for arm in r['views'][str(b)]} for b in BEAMS}
    special=['WrongFit48','WrongQ128','Order','Random']
    for j,dst in enumerate(sides):
        src=sides[1-j]
        q,bank=x[src],x[dst]
        direct=q@bank.T
        eligible=labels[src,None]!=labels[dst]
        related=(labels[src,None]//4==labels[dst]//4)&eligible
        flat=weights(direct,eligible)
        close((flat*related).sum(1)/10,truth[src])
        layout=clustered(bank,np.arange(384))
        slots=np.fromfile(out/f'order{j}.i16',dtype='<i2').reshape(128,3)
        np.testing.assert_array_equal(layout,slots.reshape(-1))
        leaf=np.fromfile(out/f'leaves{j}.bin',dtype='u1').reshape(384,48)
        with np.load(root/'exp_00331/001_neighborhood/messages.npz') as z:
            np.testing.assert_array_equal(leaf,z['Fit'][dst])
        check_scan(out,j,q,bank,leaf,books[48],r['scan'][j])
        trees={}
        for k in ('Grouped','Miswired'):
            with np.load(path/f'{k}{j}.npz') as z:
                np.testing.assert_array_equal(z['leaves'],slots)
                check_tree(bank,k,j,layout,slots,z['summary'])
                trees[k]=z['summary']
        for tag in (*SIZES,*special):
            if tag in ('Random','Order'):
                with np.load(path/f'{tag}{j}.npz') as z:
                    key='SameCost' if tag=='Random' else 'Order'
                    sample=z[key+'8']
                    assert sample.shape==(384,102 if tag=='Random' else 24)
                    close(z[key+'sim8'],direct[ROW,sample])
            else:
                kind=tag.removeprefix('Wrong')
                wire=np.fromfile(out/f'{tag}{j}.bin',dtype='u1').reshape(254,-1)
                nodes=trees['Grouped' if tag==kind else 'Miswired']
                scores=validate_packet(wire,kind,nodes,q,books,projection)
                with np.load(out/f'{tag}{j}.npz') as f:
                    trace=dict(f)
            for b,n in zip(BEAMS,VISITED,strict=True):
                if tag in special and b!=8:
                    continue
                if tag not in ('Random','Order'):
                    check_budget(r,kind,b,n)
                    sample=replay(scores,slots,b,n,trace)
                    close(trace['sim'+str(b)],direct[ROW,sample])
                top=weights(direct[ROW,sample],eligible[ROW,sample])
                overlaps=np.minimum(top,flat[ROW,sample]).sum(1)/10
                hits=(top*related[ROW,sample]).sum(1)/10
                rows[b][tag][src]=np.column_stack((overlaps,hits))
                if b==128:
                    close(overlaps,1.)
                    close(hits,truth[src])
        print('F338 audited bank',j)
    for b,methods in rows.items():
        assert set(methods)==(set(SIZES)|set(special) if b==8 else set(SIZES))
        for tag,values in methods.items():
            for col,metric in enumerate(('recall','precision')):
                stats(values[:,col],r['views'][str(b)][tag][metric])
    decision(r,rows[8])
    print('F338 independent recount passed',r['decision'],r['winner'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))

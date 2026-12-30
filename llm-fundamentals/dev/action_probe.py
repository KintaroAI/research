"""F358. Score F353 word profiles and 24 independent natural-passage rounds."""
import numpy as np

import placement_probe as placement

tree=placement.tree
INDEX=np.arange(1536).reshape(24,64).T


def spelling(words):
    """Mark each word's distinct boundary-aware character pairs."""
    def pairs(word):
        s='^'+word+'$'
        return set(zip(s,s[1:]))
    rows=[pairs(w) for w in words]
    columns=sorted(set().union(*rows))
    return tree.unit(np.asarray([[k in r for k in columns] for r in rows],float))


def bags(ids):
    a=np.zeros((len(ids),10000),np.uint8)
    a[np.arange(len(ids))[:,None],ids]=1
    return a


def rounds(x):
    """Center only across the 64 independent occurrences in the same round."""
    assert len(x)==1536
    votes=[]
    for block in np.split(x,24):
        unit=tree.unit(block.astype('f8'))
        votes.append(tree.neighbors(unit@unit.T))
    return np.stack(votes)


def pairs(labels):
    other=np.concatenate((labels[:,32:],labels[:,:32]),axis=1)
    return labels[:,:,None]==np.repeat(other.reshape(len(labels),2,32),32,axis=1)


def singles(votes,match):
    assert votes.shape==(24,64,32)
    hit=(votes*match[0]).sum(-1)
    null=np.einsum('ij,kij->k',votes.mean(0),match[1:])/64
    q99=float(np.quantile(null,.99))
    p=float((1+(null>=hit.mean()-1e-12).sum())/(len(null)+1))
    rate=dict(hit=float(hit.mean()),positions=hit.reshape(2,-1).mean(1).tolist(),
              by_bank=hit.reshape(24,2,-1).mean((0,2)).tolist(),
              by_group=hit.reshape(24,2,8,4).mean((0,1,3)).tolist(),
              null_mean=float(null.mean()),q99=q99,p=p)
    return rate,dict(votes=votes,hit=hit,null=null)


def lexical(terms,natural,neutral):
    a={'Spelling':spelling(terms)}
    b={}
    for label,x in (('Natural',natural),('Context',neutral)):
        z=bags(x)
        a['Bag-'+label]=tree.unit(z[INDEX].mean(1))
        b['Bag-'+label]=rounds(z)
    return a,b


def learned(data):
    a={'Table':tree.unit(data['table'].astype('f8'))}
    b={}
    for kind,field in (('Message','raw'),('Key','key')):
        block=data[field]
        assert block.shape[0]==52224 and np.isfinite(block).all()
        nat,hidden=block[:1536],block[-1536:]
        edited=block[1536:-1536].reshape(64,768,-1)
        v=placement.average(nat,hidden,edited,INDEX)
        a.update({kind+'-'+n:z for n,z in v.items()})
        for n,z in (('Natural',nat),('Context',hidden),
                    ('Change',nat.astype(float)-hidden.astype(float))):
            b[kind+'-'+n]=rounds(z)
    assert all(len(np.unique(z,axis=0))>=32 for z in a.values())
    return a,b


def joint(results):
    return ('negative' if 'negative' in results else
            'inconclusive' if 'inconclusive' in results else 'success')


def controls():
    placement.controls()
    order,labels=placement.design()
    truth=labels[0]
    swap=np.r_[truth[:32],(truth[32:]+1)%8]
    match=pairs(labels)
    for y,goal in ((truth,1),(swap,0),(np.arange(64),.125)):
        examples=np.tile(np.eye(64)[y],(24,1))
        a,b=singles(rounds(examples),match)
        assert a['positions']==[goal,goal] and a['hit']==goal
        assert np.allclose(b['votes'].sum(2),1)
    assert joint(['success','success'])=='success'
    assert joint(['success','inconclusive'])=='inconclusive'
    assert joint(['inconclusive','negative'])=='negative'

"""F555. Independently reconstruct tree beams, postings, both caps and finalists."""
from collections import Counter,defaultdict
import math

import numpy as np
from audit472 import events
from audit545 import features,logits,unit
from audit524 import close

eq = np.testing.assert_array_equal
N = 49152


def tree(route,z,space):
    """Check normalized summaries against original leaves and replay all beams."""
    nodes,order = z['nodes'],z['order']
    assert nodes.shape==(32767,128) and order.shape==(16384,3)
    eq(np.sort(order.ravel()),np.arange(N))
    k = route['key']
    parent = unit(k[order]).sum(1)
    while len(parent):
        n = len(parent)
        np.testing.assert_allclose(unit(parent),nodes[n-1:2*n-1],atol=.0005,rtol=0)
        parent = parent[::2]+parent[1::2]
    for width,total,visits in [(29,584,z['visited']),(64,1150,route['visited'])]:
        q = unit(route['v'][:len(visits)])
        active = np.zeros((len(q),1),dtype=int)
        weights = 0
        for level in range(14):
            children = np.repeat(active,2,axis=1)*2+1
            children[:,1::2] += 1
            score = np.empty(children.shape)
            for offset in range(0,len(q),64):
                s = slice(offset,offset+64)
                score[s] = np.sum(q[s,None]*nodes[children[s]],axis=2)
            weights += score.shape[1]
            active = np.take_along_axis(children,np.argsort(-score,kind='stable')[:,:width],1)
        assert weights==total
        eq(visits,order[active-16383].reshape(len(q),-1))
        for i in range(0,len(q),64):
            s = slice(i,i+64)
            ids = visits[s]
            dot = np.sum(k[ids]*q[s,None],2)
            keep = np.take_along_axis(ids,np.lexsort((ids,-dot))[:,:16],1)
            eq(keep,z['Tree' if width==29 else 'Even'][s])
    sizes = space['tree']
    assert sizes['nodes']==nodes.nbytes and sizes['order']==order.nbytes
    assert sizes['text']==sizes['keys']==N*256 and space['halves']==2*N*256
    assert sizes['meta']==8+8+16*4+16*128*8
    assert sizes['total']==sum(sizes[k] for k in ('keys','text','order','nodes','meta'))
    ledger = z['ledger']
    assert ledger.shape==(128,11)
    names = 'published rebuilt remapped splits split_rows projected align summaries bridge reset largest'.split()
    totals = ledger.sum(0)
    totals[-1] = ledger[:,-1].max()
    assert space['build']==dict(zip(names,totals,strict=True))
    assert totals[2]==4*N and totals[3]==4*N//3-totals[0] and totals[5]==7*totals[4]


def lexical(rows,q,letters,z,space):
    docs = [events(row,letters) for row in rows]
    count = Counter()
    inverted = defaultdict(list)
    for i,terms in enumerate(docs):
        count.update(terms)
        for key in terms:
            if len(inverted[key])<16:
                inverted[key].append(i)
    weight = {k:math.log2((len(rows)+1)/(v+1)) for k,v in count.items()}
    def candidates(request,clues):
        postings = [idx for _,term in clues for idx in inverted[term]]
        ids = set(postings)
        before = len(ids)
        for i in range(16):
            if len(ids)>=16:
                break
            ids.add(i)
        common = {i:request&docs[i] for i in ids}
        top = sorted(ids,key=lambda i:(-math.fsum(weight[k] for k in common[i]),i))[:16]
        return top,[len(request),len(clues),len(postings),before,len(ids)-before,
                    sum(len(docs[i]) for i in ids),sum(map(len,common.values()))]
    for i,row in enumerate(q):
        query = events(row,letters)
        clues = sorted((count[k],k) for k in query if k in count)[:16]
        for size,mode,w in ((8,'Lex','work'),(16,'RareKeys','full')):
            ids,amounts = candidates(query,clues[:size])
            eq(ids,z[mode][i])
            eq(amounts,z[w][i])
            assert max(amounts[2],amounts[3]+amounts[4])<=size*16
    info = space['lex']
    assert info['links']==sum(map(len,inverted.values()))
    assert info['updates']==sum(map(len,docs)) and info['events']==len(inverted)
    assert info['packed']==12*len(count)+4*(1+info['links'])
    assert info['python']>info['packed']


def checkmix(a,b,actual):
    for x,y,z in zip(a,b,actual,strict=True):
        result = []
        for i in range(32):
            key = (x,y)[i%2][i//2]
            if key not in result:
                result.append(key)
            if len(result)==16:
                break
        eq(result,z)


def chosen(z,route,old,q,records,b,writer,stats,net):
    checkmix(z['Tree'],z['Lex'],z['Mix'])
    checkmix(z['Tree'],np.r_[z['Lex'][1536:],z['Lex'][:1536]],z['Shift'])
    checkmix(z['Even'],z['RareKeys'],z['Wide'])
    eq(z['Mix'],z['Exact'])
    names = ('Even','RareKeys','Tree','Lex','Mix','Wide','Shift','Exact')
    slots = np.unique(np.vstack([z[k] for k in names]))
    key,v = route['key'],route['v']
    left,right = z['halves'].transpose(1,0,2)
    eq((unit(left)+unit(right)).astype('f2'),key[slots])
    for k in names:
        ids = z[k]
        assert ids.shape==(3072,16) and (np.diff(np.sort(ids),axis=1)>0).all()
        assert ids.min()>=0 and ids.max()<N
        if k in ('Even','RareKeys'):
            eq(ids,old[f'{k}_{b}_ids'])
            eq(z[k+'_choice'],old[f'{k}_{b}_Found'])
            continue
        if k=='Exact':
            price = np.sum(unit(key[ids])*unit(v)[:,None],2)
            close(price,z['cosine'])
        else:
            x = z[k+'_features']
            sub = np.searchsorted(slots,ids)
            features(x,records[slots],q,sub,(key[slots],left,right,v),
                     writer['prior'].double().numpy(),writer['letters'].numpy())
            price = logits((x-stats['Found_mean'])/stats['Found_sd'],net)
            close(price,z[k+'_values'])
        eq(z[k+'_choice'],np.take_along_axis(ids,np.argsort(-price,kind='stable')[:,:2],1))


def work(report,trace):
    for name,key in [('half','work'),('full','full')]:
        rows = np.concatenate([z[key] for z in trace])
        counts = report[name]
        for k,values in zip('terms clues visits reached fallback events matched reads'.split(),
                            [*rows.T,rows[:,3]+rows[:,4]],strict=True):
            assert counts[k]==dict(total=values.sum(),maximum=values.max())
    assert report['treeHalf']==[584,87] and report['treeFull']==[1150,192]
    assert report['reads']==2 and report['hidden']==127+255*2 and report['projected']==96+128*2
    assert report['Nominees']==16 and report['Found']==21*32+33 and report['trials']==2*3072

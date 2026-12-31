"""F534. Strictly visible masked views, lexical baseline and full scans."""
import numpy as np
import torch
import recsa_locator as locator
from recsa_wordbank import OFFSET,QUERY,MASK,TRAIN,mask,EQ

METHODS = ('Name','Random','Hard','Lexical')


def single(row,lex):
    x = row[:-1]
    candidates = np.arange(24,len(x)-512)
    pos = candidates[lex['target'][x[candidates]]&lex['complete'][x[candidates+1]]]
    assert len(pos)>=8 and pos[-1]<=len(x)-1-512
    return pos,mask(x[pos[:,None]+OFFSET],lex),mask(x[len(x)+QUERY],lex)


def visible(ids,lex):
    records = [single(row,lex) for row in ids]
    pos,key,query = zip(*records)
    return dict(pos=np.concatenate(pos),key=np.concatenate(key),query=np.stack(query),
                borders=np.cumsum([0]+list(map(len,pos))))


def confirm(ids,cues,lex):
    for row,a in zip(ids,cues,strict=True):
        original = single(row,lex)
        new = row.copy()
        new[-1] = 501
        if a>=0:
            assert a in original[0] and lex['target'][row[a]]
            new[a] = lex['ids'].ravel()[int(row[a]==lex['ids'].ravel()[0])]
            assert new[a]!=row[a]
        for x,y in zip(original,single(new,lex),strict=True):
            EQ(x,y)


def frequency(keys):
    s = np.sort(keys,axis=1)
    new = np.ones_like(s,dtype=bool)
    new[:,1:] = s[:,1:]!=s[:,:-1]
    df = np.bincount(s[new],minlength=MASK+1)
    weight = np.log((len(keys)+1)/(df+1))+1
    weight[MASK] = 0.
    return weight


def lexical(keys,q,w):
    x = np.sort(keys,axis=1)
    breaks = np.ones_like(x,dtype=bool)
    breaks[:,1:] = x[:,1:]!=x[:,:-1]
    where = np.flatnonzero(breaks)
    count = np.diff(np.r_[where,x.size])
    norms = np.bincount(where//x.shape[1],weights=(count*w[x[breaks]])**2,minlength=len(keys))
    question = np.bincount(q,minlength=MASK+1)
    product = (question*w*w)[keys].sum(1)
    return product/np.maximum(np.sqrt(norms)*np.linalg.norm(question*w),1.e-12)


def tfidf(views,w):
    b = views['borders']
    return np.concatenate([lexical(views['key'][a:c],q,w)
                  for a,c,q in zip(b[:-1],b[1:],views['query'],strict=True)])


def lexical_check(views,w):
    b = views['borders']
    for i in range(5):
        x,q = views['key'][b[i]:b[i]+80],views['query'][i]
        z = lexical(x,q,w)
        def literal(v):
            row = np.bincount(v,minlength=len(w))*w
            return row/max(1.e-12,np.linalg.norm(row))
        np.testing.assert_allclose(z,np.array([literal(k)@literal(q) for k in x]),atol=1.e-12,rtol=0.)


@torch.no_grad()
def score(views,model):
    h = locator.embed(model,views['query'],1)[0]
    out = []
    b = views['borders']
    for j in range(0,len(h),48):
        n = min(len(h),j+48)
        key = locator.embed(model,views['key'][b[j]:b[n]],0)[0]
        row = torch.as_tensor(np.repeat(np.arange(j,n),np.diff(b[j:n+1])),device='cuda')
        out.append((key*h[row]).sum(1).cpu().numpy())
    return np.concatenate(out)


def rank(views,models,w=None):
    s = {label:score(views,m) for label,m in models.items()}
    if w is not None:
        s['Lexical'] = tfidf(views,w)
    assert all(np.isfinite(v).all() for v in s.values())
    b = views['borders']
    out = {}
    for label,z in s.items():
        choice = np.stack([l+np.argsort(-z[l:r],kind='stable')[:8] for l,r in zip(b,b[1:])])
        out[label+'_score'] = z
        out[label+'_rank'] = choice
    return out


def assess(views,ids,target,cue,ranks):
    out = {}
    for name in METHODS:
        pos = views['pos'][ranks[name+'_rank']]
        hit = pos//8==cue[:,None]//8
        spelling = ids[np.arange(len(ids)),pos[:,0]]==target
        out[name] = dict(hit=hit[:,0],eight=hit.any(1),exact=pos[:,0]==cue,other=spelling&~hit[:,0])
    return out

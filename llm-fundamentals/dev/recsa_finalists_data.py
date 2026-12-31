"""F551. Preserve F545 and F548 addresses and inputs to both original readers."""
import numpy as np
import torch
from lexbank_panel import material
from prekey_index import unit
from subword_common import load
from recsa_sharedprice_read import joint,shared,copy_probability
from recsa_utility_model import issued
from recsa_pointer_model import batch

eq=np.testing.assert_array_equal
RANKERS=dict(Original='Reference',Exact='Exact',Found='FoundCombine',
             Forced='ForcedCombine',Words='FoundWords')
READERS=('Shared','Pointer')


def slates(paths,panel):
    forced=np.load(paths[545]/'outputs.npz')
    chosen=np.load(paths[548]/'outputs.npz')
    counts=load(paths[548]/'verified.json')['totals']
    r={}
    for family in ('Fold','Rare'):
        for method,k in RANKERS.items():
            ids=[]
            expected=[0,0]
            for b in range(2):
                prefix=f'{family}_{b}_'
                h=slice(3072*b,3072*(b+1))
                a=(forced if method=='Original' else chosen)[prefix+k]
                eq(forced[prefix+'ask'],panel['ask'][h])
                eq(forced[prefix+'truth']>=0,panel['present'][h])
                eq(np.sort(a,axis=1),np.sort(forced[prefix+'ids'],axis=1))
                ids.append(a[:,:2])
                for j in (0,1):
                    expected[j]+=int((a[:,:j+1]==forced[prefix+'truth'][:,None]).any(1).sum())
            eq(expected,counts[family]['Exact' if method=='Exact' else k][:2])
            r[family+'_'+method]=np.vstack(ids)
    return r


def selected(paths,panel,allids):
    source=np.load(paths[478]/'sources.npz')
    for b in range(2):
        f=np.load(paths[478]/f'b{b}-keys.npz')
        k,v=unit(f['key']),unit(f['v'])
        bank=material(source,b)
        for i in range(3072*b,3072*(b+1),128):
            sl=slice(i,i+128)
            q=v[i%3072:i%3072+128]
            ids={name:a[sl] for name,a in allids.items()}
            sim={name:(q[:,None]*k[a]).sum(2) for name,a in ids.items()}
            text={name:bank[a] for name,a in ids.items()}
            eq(text['Rare_Original'],panel['records'][sl])
            np.testing.assert_allclose(sim['Rare_Original'],panel['cosine'][sl],atol=1e-13,rtol=0)
            yield sl,ids,sim,text


@torch.no_grad()
def qualify(models,paths,panel,addresses):
    old=np.load(paths[546]/'Shared.npz')
    lm,_,scorer,pointer,emb=models
    for sl,_,sim,txt in selected(paths,panel,addresses):
        if sl.start not in (0,3072):
            continue
        q=panel['query'][sl]
        y=panel['target'][sl]
        a=txt['Rare_Original']
        c=sim['Rare_Original']
        for rev in (0,1):
            z=a[:,::(-1 if rev else 1)].copy()
            s=c[:,::(-1 if rev else 1)].copy()
            w=shared(lm,scorer,'Shared',q,y,z,s)
            p=copy_probability(lm,pointer,emb,q,y,z,s)
            np.testing.assert_allclose(w['cost'],old['cost'][sl],atol=2e-11,rtol=0)
            np.testing.assert_allclose(p['cost'],panel['pointer'][sl],atol=2e-6,rtol=0)
            y2=y.copy()
            y2[:,1:]=(y2[:,1:]+1721)%10000
            u=shared(lm,scorer,'Shared',q,y2,z,s)
            t=copy_probability(lm,pointer,emb,q,y2,z,s)
            eq(w['observed'],u['observed'])
            eq(w['reference'],u['reference'])
            eq(w['cost'][:,0],u['cost'][:,0])
            eq(p['cost'][:,0],t['cost'][:,0])
        print('Replayed F546 for both candidate orders and changed future',sl.start,flush=True)


@torch.no_grad()
def compute(models,paths,panel,allids):
    from recsa_sharedprice_read import prior
    lm,_,scorer,pointer,emb=models
    hidden=np.load(paths[544]/'pred.npz')
    states,entropy=hidden['hidden'],hidden['entropy']
    ref,recent=joint(lm,panel['query'],panel['target'])
    eq(recent,panel['suffix'])
    byname={}
    def add(k,x):
        byname.setdefault(k,[]).append(x)
    nread=0
    npadded=0
    src=np.load(paths[478]/'sources.npz')
    for sl,ids,cos,text in selected(paths,panel,allids):
        x=panel['query'][sl]
        y=panel['target'][sl]
        index=np.hstack(list(ids.values()))
        # Assign one shared row to each distinct (prompt,record). Pad only the last batch.
        distinct,first,reverse=np.unique(index+49152*np.arange(128)[:,None],return_index=True,return_inverse=True)
        nread+=len(distinct)
        mapping=reverse.reshape(index.shape)
        packed=np.concatenate(list(text.values()),axis=1).reshape(-1,128)[first]
        pad=np.arange((len(packed)+31)//32*32)%len(packed)
        npadded+=len(pad)
        pos=(distinct//49152)[pad]
        price,forecast=joint(lm,x[pos],y[pos],packed[pad])
        h=torch.as_tensor(states[sl],device='cuda')
        ent=torch.as_tensor(entropy[sl],device='cuda')
        for j,k in enumerate(ids):
            lookup=mapping[:,j*2:2*j+2]
            m=price[lookup]
            views=np.concatenate((recent[sl,None],forecast[lookup]),axis=1)
            w=prior(scorer,m,ref[sl],cos[k])
            values=batch(dict(text=np.column_stack((x,y)),records=text[k],cos=cos[k]))
            t,words=values['text'],values['records']
            # Match F544's 32-row GEMMs, including the pointer projections.
            pieces=[pointer(emb,*args) for args in zip(*(a.split(32) for a in
                    (h,ent,t[:,95:-1],words,values['cos'])),strict=True)]
            g,p=(torch.cat(x) for x in zip(*pieces))
            mass=(p.double()*(words.flatten(1)[:,None]==t[:,-32:,None])).sum(-1).cpu().numpy()
            rate=g.double().sigmoid().cpu().numpy()
            cost=-np.log2((1-rate)*np.exp2(-recent[sl])+rate*mass)
            bank=src['bank'][sl.start//3072]
            match=bank[ids[k]]==panel['ask'][sl,None]
            hit,choice=np.where(match)
            eq(views[hit,choice+1],panel['located'][sl][hit])
            for key,v in dict(ids=ids[k],match=match,views=views,price=m,cos=cos[k],prior=w,gate=rate,
                              mass=mass,Shared=issued(w,views),Pointer=cost).items():
                add(k+'_'+key,v)
    raw={k:np.concatenate(v) for k,v in byname.items()}
    old=np.load(paths[546]/'Shared.npz')
    for k,base in (('Shared',old['cost']),('Pointer',panel['pointer'])):
        np.testing.assert_allclose(raw['Rare_Original_'+k],base,rtol=0,atol=2.e-11)
    raw.update(recent=recent,pairs=panel['pairs'],reference=ref)
    return raw,dict(views=nread,padded=npadded,possible=6144*20,
                    Shared=[637,352],Pointer=[127,32],pointer_scores=32*256)

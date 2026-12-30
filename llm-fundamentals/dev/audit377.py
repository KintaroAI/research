"""F377. Independent CPU reconstruction of templates, likelihoods and both assignments."""
from pathlib import Path
import math
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

from audit363 import projected
from subword_model import Reader
from subword_common import HERE,digest,load,fingerprint
import binding_head

SPEC=HERE.parent/'tasks/00365-subword-handoff.json'
VERBS=['gave','sold','lent']
REVERSE=['received','bought','borrowed']
PAIRS='Jack Bob Jim Dan Bill Joe Alex John Henry Adam Matt Harry Paul Ray Fred Leo'.split()
OBJECTS='ball book toy bike'.split()
eq=np.testing.assert_array_equal
close=np.testing.assert_allclose


def parse(tok,ids,one):
    text=tok.decode(ids.tolist())
    eq(tok.encode(text).ids,ids)
    assert text.startswith(' ') and text.endswith('.')
    words=text[:-1].split()
    early=words[0]=='Today'
    assert early or words[-1]=='today'
    actor,verb,article,noun,prep,other=words[1:] if early else words[:-1]
    assert prep in ('to','from') and article in ('a','the')
    pair=PAIRS.index(actor)//2
    inverse=prep=='from'
    if one:
        assert prep=='to' and other=='school' and verb=='carried'
        kind=0
    else:
        kind=(REVERSE if inverse else VERBS).index(verb)
        assert PAIRS.index(other)==PAIRS.index(actor)^1
    block=kind*32+OBJECTS.index(noun)*8+pair
    return block,early,inverse,actor,(other if inverse else actor),article


def examples(tok,d,one,seen):
    valid=set()
    rows=[parse(tok,x,one) for x in d['ids']]
    assert len(set(rows))==len(rows)==(256 if one else 1536)
    assert not set(d['names'].ravel()).intersection(seen)
    eq([tok.decode([int(k)]).strip() for k in d['names'].ravel()],PAIRS)
    assert tok.decode(d['bridge'].tolist())==' In other words,'
    for i,(a,(b,c)) in enumerate(zip(d['q'],d['r'])):
        q,l,r=rows[a],rows[b],rows[c]
        assert q[0]==l[0]==r[0]==d['block'][i]
        assert q[5]=='a' and l[5]==r[5]=='the'
        assert l[1:3]==r[1:3] and l[3]!=r[3] and l[4]!=r[4]
        assert (q[4]==r[4])==d['y'][i]
        assert (q[2]!=r[2])==d['inverse'][i]
        assert 2*q[1]+r[1]==d['position'][i] and (q[1]!=r[1])==d['moved'][i]
        if not one:
            eq(np.sort(d['ids'][b]),np.sort(d['ids'][c]))
        if i%2:
            eq(d['r'][i],d['r'][i-1])
            assert d['y'][i]!=d['y'][i-1]
            x=rows[d['q'][i-1]]
            assert x[:3]==q[:3] and x[3]!=q[3]
        valid.add((a,r[1],r[2]))
    assert len(valid)==len(d['q'])==(256 if one else 3072)
    return rows


@torch.no_grad()
def fitted(root,h,z):
    projected(root,'Paired',dict(Message=z['raw'],Key=z['key']))
    x=(z['packet'].astype('f4')-h['mean'])/h['sd']
    for name in ('Matched','Initial','Displaced'):
        m=binding_head.network()
        m.load_state_dict({k:torch.from_numpy(h[name+'-'+k]) for k in m.state_dict()})
        address=torch.nn.functional.normalize(m(torch.from_numpy(x)),dim=1).numpy()
        close(address,z[name],atol=2e-6)


@torch.no_grad()
def costs(root,d,trace):
    path=root/'exp_00258/001_dense'
    assert digest(path/'terminal.pt')==load(path/'verified.json')['training']['weights']
    m=Reader()
    m.load_state_dict(torch.load(path/'terminal.pt',map_location='cpu',weights_only=True))
    m.eval()
    bridge=d['bridge'].tolist()
    prompts=[d['ids'][i].tolist()+bridge+d['ids'][j].tolist()
             for i,pair in zip(d['q'],d['r']) for j in pair]
    losses=[]
    for x in torch.tensor(prompts).split(32):
        # Include the last token. Causal masking keeps the scoring rows independent.
        logits=m(x,(slice(None),slice(11,19))).double()
        given=logits.gather(-1,x[:,12:,None]).squeeze(-1)
        losses.append(((logits.logsumexp(-1)-given)/math.log(2)).numpy())
    bits=np.concatenate(losses).reshape(-1,2,8)
    close(trace['bits'],bits,rtol=2e-5,atol=1e-4)


def feature(name,d,z):
    if name in ('First','Mention','Rule'):
        output=[]
        for x,y in zip(d['ids'],z['read']):
            if name=='First':
                output.append(int(x[0]))
            elif name=='Mention':
                output.append(next(k for k in x if k in d['names']))
            else:
                people=[k for k in y if k in d['names']]
                marks=[k for k in y if k in d['prep']]
                value=-1
                if len(people)==1:
                    value=people[0]
                if len(people)==2 and len(marks)==1:
                    value=people[0 if marks[0]==d['prep'][0] else 1]
                output.append(value)
        labels=np.array(output)
        v=labels[d['q'],None]
        return ((v!=-1)&(v==labels[d['r']])).astype(float)
    if name=='Counts':
        sets=[set(x) for x in d['ids']]
        assert all(len(x)==8 for x in sets)
        return np.array([[len(sets[i]&sets[j])/8 for j in row] for i,row in zip(d['q'],d['r'])])
    x=z[{'Raw':'packet','Content':'key'}.get(name,name)].astype(float)
    return np.array([[x[i]@x[j]/np.linalg.norm(x[i])/np.linalg.norm(x[j]) for j in row]
                     for i,row in zip(d['q'],d['r'])])


def summary(two,d,hit,ok):
    x=hit[ok]
    result=dict(total=float(x.mean()),n=len(x),ties=int((x==.5).sum()),
                paired=float(((x[::2]+x[1::2])==2).mean()),
                positions=[float(hit[ok&(d['position']==j)].mean()) for j in range(4)])
    if two:
        masks=[ok&(d['inverse']==i) for i in (0,1)]
        result['direction']=[float(hit[m].mean()) for m in masks]
        result['crossing']=[[float(hit[m&(d['moved']==j)].mean()) for j in (0,1)] for m in masks]
        result['verbs']={v:[float(hit[m&(d['block']//32==j)].mean()) for m in masks]
                         for j,v in enumerate(VERBS)}
    return result


def audit(out,root):
    s=load(out/'scores.json')
    assert s==load(out/'verified.json') and s['setup']==digest(out/'setup.json')
    setup=load(out/'setup.json')
    assert setup['spec_sha256']==digest(SPEC) and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for name,sha in setup['code'].items():
        assert digest(HERE/(name+'.py'))==sha
    f=root/'exp_00375/001_actors'
    prior=load(f/'verified.json')
    assert digest(f/'verified.json')==setup['f375']
    assert digest(root/'exp_00258/001_dense/verified.json')==setup['f258']
    for name in ('heads','data'):
        assert digest(f/(name+'.npz'))==prior['raw'][name]
    with np.load(f/'heads.npz') as z:
        h=dict(z)
    seen=set(np.load(f/'data.npz')['train'].ravel())
    tok=Tokenizer.from_file(str(root/'exp_00257/001_corpus/tokenizer.json'))
    fields={}
    for name,sha in s['raw'].items():
        path=out/(name+'.npz')
        assert digest(path)==sha
        with np.load(path) as z:
            fields[name]=dict(z)
        assert all(np.isfinite(x).all() for x in fields[name].values())
    for name in ('One','Two'):
        d,z,tr=[fields[name+'-'+k] for k in ('texts','packets','choices')]
        one=name=='One'
        assert setup['pairs'][name]=={k:fingerprint(x) for k,x in d.items()}
        assert setup['checks'][name]=={k:fingerprint(x) for k,x in z.items()}
        rows=examples(tok,d,one,seen)
        terms=set(d['ids'].ravel())
        assert setup['exposure'][name]==dict(total=len(terms),seen=len(terms&seen),names_seen=0)
        fitted(root,h,z)
        valid=np.ones(32 if one else 96,dtype=bool)
        for (i,*_),x,y in zip(rows,d['ids'],z['read']):
            if (x!=y).any():
                valid[i]=False
        eq(valid,tr['keep'])
        assert valid.mean()>=.9
        if not one:
            assert min(v.mean() for v in np.split(valid,3))>=.8
        views=s['views'][name]
        if one or setup['opportunity']['ready']:
            costs(root,d,tr)
        else:
            assert 'LM' not in views and 'bits' not in tr
        for arm,metrics in views.items():
            sim=-tr['bits'].sum(2) if arm=='LM' else feature(arm,d,z)
            close(sim,tr[arm+'-score'],rtol=0,atol=1e-12)
            gap=sim[np.arange(len(sim)),d['y']]-sim[np.arange(len(sim)),1-d['y']]
            hit=np.where(np.abs(gap)<=1e-9,.5,(gap>0).astype(float))
            eq(hit,tr[arm+'-hit'])
            assert metrics['eligible']==summary(not one,d,hit,valid[d['block']])
            assert metrics['full']==summary(not one,d,hit,np.ones(len(hit),bool))
        if one:
            eq(tr['bits'],fields['pilot']['bits'])
            u=views['LM']['eligible']
            assert u==setup['opportunity']['measures']
            ready=u['total']>=.7 and min(u['positions'])>=.6 and u['paired']>=.4
            assert ready==setup['opportunity']['ready']
        print('Checked',name,len(d['q']),'decisions and',len(views),'methods',flush=True)
    a,b=[s['views'][k]['Matched']['eligible'] for k in ('One','Two')]
    g=dict(single=a['total']>=.9,both=min(b['direction'])>=.7,
           crossed=min(np.ravel(b['crossing']))>=.6,verbs=min(v[1] for v in b['verbs'].values())>=.55)
    assert g==s['result']['gates']
    assert s['result']['decision']==s['decision']==('success' if all(g.values()) else 'negative')
    print('F377 independent recount complete')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))

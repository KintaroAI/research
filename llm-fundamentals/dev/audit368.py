"""F368. Independent CPU check of text, subject attachment and every comparison."""
from itertools import product
import json
from pathlib import Path
import re
import sys

import numpy as np
from audit257 import digest,load
from audit363 import projected
from subword_holdout import stems
import action_panel as prior

SPEC=Path(__file__).resolve().parents[1]/'tasks/00356-subword-attachments.json'
eq=np.testing.assert_array_equal
NAMES=(('Tim','Sam'),('Ben','Tom'))
ARMS=('Paired','Copy','Unpaired')


def corpus(root,inputs,training):
    paths,_,tok,*_=prior.sources(root)
    rows=re.findall(r'^\| ([a-z]+) \| ([12]) \| ([AB]) \| ([a-z ]+) \| ([a-z ]+) \|$',
                    SPEC.with_suffix('.md').read_text(),flags=re.M)
    assert len(rows)==32
    terms='bow wave match trunk club line crane spring'.split()
    taillabel={}
    for i,(word,g,side,a,b) in enumerate(rows):
        assert (word,int(g),side)==(terms[i//4],i//2%2+1,'AB'[i%2])
        context=set()
        for k,frag in enumerate((a,b)):
            words=frag.split()
            assert words.count(word)==1 and len(words)==6
            words.remove(word)
            for token in words:
                context.update(stems(token))
            tail=tuple(tok.encode(' '+frag+'.').ids)
            assert len(tail)==7
            taillabel[tail]=(i,k)
        if i%2:
            assert not context.intersection(previous)
        previous=context
    assert len(taillabel)==64
    lines=[]
    assignment=[]
    ordered=[]
    ids=inputs['ids']
    for j,sequence in enumerate(ids):
        text=tok.decode(sequence.tolist())
        eq(tok.encode(text).ids,sequence)
        names=NAMES[(j//8)%2]
        sentences=text.strip().split('. ')
        assert text.count('.')==2 and text.endswith('.') and len(sentences)==2
        who=[s.split()[0] for s in sentences]
        assert sorted(who)==sorted(names)
        roles=[]
        for k,span in enumerate(sequence.reshape(2,8)):
            row,sense=taillabel[tuple(span[1:])]
            assert row==j//16*2+(j//4)%2
            assert sense==(j//2+k)%2
            assert tok.decode([int(span[0])])==' '+who[k]
            roles.append(sense)
        assignment.append(roles[who.index(names[0])])
        assert assignment[-1]==j%2
        lines.append(text)
        ordered.append(sequence if who[0]<who[1] else np.roll(sequence,8))
        masked=re.sub(' (?:Tim|Sam|Ben|Tom) ', ' Max ',text)
        eq(tok.encode(masked).ids,inputs['hidden'][j])
    assert len(set(lines))==256
    eq(np.sort(ids[::2],axis=1),np.sort(ids[1::2],axis=1))
    assert np.all(np.flatnonzero((ids[::2]!=ids[1::2]).any(0))==[0,8])
    wanted=set(map(bytes,np.vstack((ids,inputs['hidden']))))
    assert len(wanted)==320
    for name,x in prior.training(paths):
        info=training[name]
        count=np.bincount(x.ravel(),minlength=10000)
        assert info['min_exposure']==count[np.unique(ids)].min()>0
        assert info['starts']==(x.shape[-1]-15)*(1 if x.ndim==1 else len(x))
        table=np.zeros(10000,bool)
        table[np.r_[np.unique(ids[:,8]),inputs['hidden'][0,8]]]=True
        z=x.ravel()
        for start in range(0,len(z),1<<20):
            positions=start+np.flatnonzero(table[z[start:start+(1<<20)]])-8
            if x.ndim==2:
                positions=positions[(positions%64)<=48]
            positions=positions[(positions>=0)&(positions+16<=len(z))]
            assert wanted.isdisjoint(map(bytes,z[positions[:,None]+np.arange(16)]))
        print('No training matches',name,flush=True)
    return lines,np.stack(ordered),np.asarray(assignment)


def base(ids):
    bins=np.zeros((len(ids),10000),dtype='<u2')
    for j,row in enumerate(ids):
        values,counts=np.unique(row,return_counts=True)
        bins[j,values]=counts
    return bins


def representations(out,root,ids,ordered,hidden,checks):
    import torch
    data={'First':base(ids[:,:1]),'Counts':base(ids)}
    for arm in ARMS:
        fields=dict(np.load(out/(arm+'.npz')))
        eq(fields['read'][:256],ids)
        intact=int((fields['read'][256:]==hidden).all(1).sum())
        assert checks[arm]==dict(masked=intact,originals=256)
        projected(root,arm,fields)
        for k in ('Message','Key'):
            name=arm+'-'+k
            data[name]=fields[k][:256]
            data[name+'-Masked']=fields[k][256:]
            data[name+'-Change']=fields[k][:256].astype(float)-fields[k][256:]
        if arm=='Paired':
            projected(root,arm,dict(Message=fields['raw'],Key=fields['keys']))
            sequences=fields['ids']
            eq(ids,sequences[:256])
            eq(ordered,sequences[256:512])
            blocks=ordered.reshape(512,8)
            eq(np.hstack((blocks,blocks)),sequences[512:])
            eq(fields['raw'][:256],fields['Message'][:256])
            eq(fields['keys'][:256],fields['Key'][:256])
            # Sorted passages are real members of the counterbalanced original set.
            by_text={bytes(x):v for x,v in zip(ids,fields['Key'][:256])}
            data['Sorted']=np.stack([by_text[bytes(x)] for x in ordered])
            eq(data['Sorted'],fields['keys'][256:512])
            weights=torch.load(root/'exp_00332/001_align/Paired.pt',map_location='cpu',weights_only=True)
            table=weights['tree.base.table.weight'][:10000].numpy()
            eq(fields['table'],table)
            data['LocalTable']=table[ordered.reshape(-1,2,8)].astype(float).mean(2).reshape(256,-1)
            data['LocalCounts']=base(blocks).reshape(256,-1)
            data['LocalKey']=fields['keys'][512:].reshape(256,-1)
    return data


def recount(x,owner,arrays,reported):
    unit=x.astype(float)
    ix=np.arange(256)
    for word,pair in product(range(8),range(2)):
        rows=ix[(ix//32==word)&(ix//8%2==pair)]
        assert len(rows)==16
        unit[rows]-=unit[rows].mean(0)
    norms=np.linalg.norm(unit,axis=1)
    unit[norms>0]/=norms[norms>0,None]
    records=[]
    sims=[]
    votes=[]
    for i in range(512):
        group,q,t,a=i//8,i//4%2,i//2%2,i%2
        j=4*group+2*q+a
        opts=[4*(group^1)+2*t+h for h in (0,1)]
        cosine=np.array([unit[j]@unit[r] for r in opts])
        vote=np.array([.5,.5]) if abs(cosine[0]-cosine[1])<=1e-9 else np.eye(2)[cosine.argmax()]
        hit=vote@(owner[opts]==owner[j])
        sims.append(cosine)
        votes.append(vote)
        records.append([j//32,j//16%2,j//8%2,group%2,int(q!=t),hit])
    np.testing.assert_allclose(sims,arrays['sim'].reshape(-1,2),atol=1e-12)
    eq(votes,arrays['votes'].reshape(-1,2))
    z=np.asarray(records)
    hits=z[:,-1]
    eq(hits,arrays['hit'].ravel())
    for field,label in enumerate(('words','sets','names','ways','orders')):
        eq(reported[label],[hits[z[:,field]==k].mean() for k in np.unique(z[:,field])])
    eq(reported['ties'],np.count_nonzero(hits==.5))
    assert reported['breadth']==sum(v>.5 for v in reported['words'])
    assert reported['rate']==hits.mean()
    null=[]
    for group in product((0,1),repeat=8):
        v=hits.copy()
        for word,flip in enumerate(group):
            if flip:
                v[z[:,0]==word]=1-v[z[:,0]==word]
        null.append(v.mean())
    eq(arrays['null'],null)
    assert reported['p']==sum(y>=hits.mean() for y in null)/256


def main(out,root):
    s=load(out/'verified.json')
    c=load(out/'setup.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert all(digest(Path(__file__).with_name(k+'.py'))==h for k,h in c['code'].items())
    assert all(digest(out/(k+'.npz'))==h for k,h in s['raw'].items())
    assert c['spec_sha256']==digest(SPEC)
    a=dict(np.load(out/'inputs.npz'))
    text,ordered,owner=corpus(root,a,c['training'])
    assert digest(out/'examples.html')==s['page']
    payload=json.loads((out/'examples.html').read_text().split('const d=',1)[1].splitlines()[0])
    assert payload['text']==text and len(payload['shuffle'])==512
    data=representations(out,root,a['ids'],ordered,a['hidden'],s['reads'])
    assert set(data)==set(s['views'])==set(payload['scores'])
    for k,x in data.items():
        with np.load(out/(k+'.npz')) as z:
            recount(x,owner,z,s['views'][k])
            eq(z['sim'].ravel(),payload['scores'][k]['sim'])
    v=s['views']
    candidates=('Copy-Key','Unpaired-Key','Counts','First')
    best=max(v[k]['rate'] for k in candidates)
    assert v['First']['orders']==[1.,0.] and v['Counts']['ties']==512
    q=v['Paired-Key']
    assert s['result']['best']==[k for k in candidates if v[k]['rate']==best]
    gap=q['rate']-best
    assert s['result']['gap']==gap
    checks=dict(total=q['rate']>=.625,directions=all(x>=.55 for x in q['ways']),
                orders=all(x>=.6 for x in q['orders']),coverage=q['breadth']>=6,gap=gap>=.05)
    assert checks==s['result']['checks']
    expected='negative' if not all(checks.values()) else ('success' if q['p']<=.05 else 'inconclusive')
    assert s['result']['decision']==s['decision']==expected
    print('Verified all actor assignments, scores and browser inputs.',len(data),expected)


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))

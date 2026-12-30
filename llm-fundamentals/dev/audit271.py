"""F271. NumPy audit of permissions, generated roles, search geometry and exact openings."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit257 import load, digest
from audit261 import effects
from subword_role_panel import build, HERE, SPEC


CASES = dict(original=range(4),verbs=(4,5),bare=(6,7))
ARMS = ('Vector','Order','Consequence')
ORDER = ('same','opposite')


def inputs(out,f257,f259,f265):
    s = load(out/'setup.json')
    assert s['spec_sha256']==digest(SPEC) and '3090' in s['device']
    task = load(SPEC)
    assert task['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for gate,obs in zip(task['input']+task['control']+task['measurement'],s['observations'],strict=True):
        assert (gate['group'],gate['metric'])==(obs['group'],obs['metric'])
        assert gate['op']=='==' and gate['limit']==obs['value']==0 and obs['count']>=gate['min_count']
    assert {'subword_role_panel','subword_roles','audit271','test_subword_roles'}<=s['code'].keys()
    prior = {}
    for name,d in (('f257',f257),('f259',f259),('f265',f265)):
        assert s[name]==digest(d/'verified.json')
        record = prior[name] = load(d/'verified.json')
        assert record==load(d/'scores.json') and record['setup']==digest(d/'setup.json')
    for src in (out,f259,f265):
        info = load(src/'setup.json')
        assert info['f257']==s['f257']
        for module,sha in info['code'].items():
            assert digest(HERE/(module+'.py'))==sha
    for name,sha in load(f257/'setup.json')['artifacts'].items():
        assert digest(f257/name)==sha
    for part,entry in prior['f257']['splits'].items():
        assert digest(f257/(part+'.bin'))==entry['sha']
    old = load(f265/'setup.json')
    assert prior['f257']['decision']==prior['f265']['decision']=='success'
    assert old['f259']==s['f259'] and old['frozen']==digest(f265/'frozen.npz')
    assert s['states']['Vector']==old['frozen_state'] and len(set(s['states'].values()))==3
    assert s['weights']['Vector']==old['weights']==digest(f259/'Vector.pt')
    assert prior['f259']['updates']['Vector']['weights']==old['weights']
    assert prior['f265']['training']['steps']==2000
    for name in ('Order','Consequence'):
        assert s['weights'][name]==prior['f265']['training']['weights'][name]==digest(f265/(name+'.pt'))
        assert prior['f265']['raw'][name]==digest(f265/(name+'.npz'))
        c = s['controls']['known'][name]
        assert c['queries']==c['output_changed_on_detail_swap']==512
        assert c['addresses_changed']==c['strict']==c['output_changed_on_key_swap']>0
    for key,acc in s['controls']['analytic'].items():
        assert key in ('role','mention','marker','bag')
        for k in CASES:
            for o in ORDER:
                goal = {'role':1,'mention':int(o=='same'),'marker':.5 if k=='bare' else 1,'bag':.5}
                assert acc[k][o]==goal[key]
    assert digest(out/'detail.npz')==s['detail']
    return s


def roles(p,pieces):
    """Parse by word, independently of the rendering code."""
    def words(ids):
        t = b''.join(pieces[i] for i in ids).decode()
        assert t.startswith(' ') and t.endswith('.')
        return t[:-1].split()
    assert len(set(p.groups))==len(p.groups)
    for i,(a,b,o) in enumerate(p.groups):
        for j in range(8):
            for d in range(2):
                s = words(p.source[i,j,d])
                assert len(s)==7
                if 'was' in s:
                    assert s[1:4]==['was','given','the'] and s[4:6]==[o,'by'] and j==7
                    first,last,donor,taker = s[0],s[-1],s[-1],s[0]
                elif 'again' in s:
                    assert [s[k] for k in (0,2,4,5,6)]==['Then','gave','the',o,'again'] and j==6
                    first,last,donor,taker = s[1],s[3],s[1],s[3]
                else:
                    assert s[0]=='Then' and s[3:5]==['the',o]
                    assert s[2]=='gave got handed received sent took'.split()[j]
                    first,last = s[1],s[-1]
                    assert s[5]==('to' if s[2] in ('gave','handed','sent') else 'from')
                    donor,taker = (first,last) if s[5]=='to' else (last,first)
                assert (donor,taker)==((b,a) if d else (a,b))
                assert words(p.consequence[i,j,d])==['Later',taker,'passed','the',o,'to',donor]
                assert words(p.order[i,j,d])==['Later',first,'passed','the',o,'to',last]


def detail(p,y,target,c):
    exact = (y==p.source).all(-1)
    assert exact.mean()==c['source']['exact'] and exact.mean(0).tolist()==c['source']['frame_direction']
    positions = [(1,6)]*6+[(1,3),(0,6)]
    actors = np.empty_like(exact)
    for f,(a,b) in enumerate(positions):
        actors[:,f] = (y[:,f,:,a]==p.source[:,f,:,a])&(y[:,f,:,b]==p.source[:,f,:,b])
    assert actors.mean(0).tolist()==c['source']['actors'] and actors.mean()==c['source']['both_actors']
    assert exact.mean(0).min()>=.90 and actors.mean(0).min()>=.95
    assert c['future_sha']==sha256(np.ascontiguousarray(target)).hexdigest()
    future = (target.reshape(-1,2,8)==p.consequence[:,0]).all(-1)
    assert future.mean(0).tolist()==c['future'] and future.mean(0).min()>=.90
    assert not (p.source==p.source[:,:,::-1]).all(-1).any()
    bad = y[:,:,::-1]==p.source
    names = np.stack([bad[:,j,:,a]&bad[:,j,:,b] for j,(a,b) in enumerate(positions)],1)
    assert names.mean(0).max()<=.05 and names.mean(0).tolist()==c['bad']['actors']
    assert bad.all(-1).mean()==c['bad']['exact'] and names.mean()==c['bad']['both_actors']


def unpack(w):
    assert w.dtype==np.uint8 and w.ndim==2 and w.shape[1]==1024
    x = w.view('<f2').astype('f8').reshape(-1,512)
    assert np.isfinite(x).all() and abs(np.linalg.norm(x.reshape(-1,256),axis=1)-1).max()<.001
    return x


def geometry(keys,text):
    """Compute a 16 by 8 table per group. Score against physical archive positions."""
    assert text.shape==(2048,1024)
    x = (unpack(keys)-unpack(text).mean(0)).reshape(-1,16,512)
    n = np.linalg.norm(x,axis=-1,keepdims=True)
    x = np.divide(x,n,out=np.zeros_like(x),where=n!=0)
    dots = x@x[:,:8].transpose(0,2,1)
    votes,index,frames,orders,truth = [],[],[],[],[]
    for q in range(8):
        for j in range(4):
            if (q in (0,1) and j in (0,1)) or (q in (2,3) and j in (2,3)):
                continue
            for d in range(2):
                delta = dots[:,2*q+d,2*j+1]-dots[:,2*q+d,2*j]
                zero = (n[:,2*q+d,0]*n[:,2*j,0]*n[:,2*j+1,0])==0
                pick = np.where(zero|(abs(delta)<=1e-9),0,np.sign(delta)).astype('i8')
                votes.append(pick)
                index.append(16*np.arange(len(x))+2*j+(pick==1))
                frames.append(q)
                orders.append(int((q in (0,2,4,6))!=(j in (0,2))))
                truth.append(16*np.arange(len(x))+2*j+d)
    return (np.stack(votes,1),np.stack(index,1),np.array(frames),
            np.array(orders),np.stack(truth,1))


def interval(groups,matrix,same,opposite):
    both = same|opposite
    means = np.stack([matrix[:,m].mean(1) for m in (both,same,opposite)],axis=1)
    ci = effects(groups,means)
    return [ci['same_order'],ci['opposite_order']]


def recount(p,y,record):
    votes,pos,frame,orientation,truth = geometry(record['keys'],record['text'])
    assert votes.shape==pos.shape==(len(p.groups),48)
    assert np.array_equal(votes,record['votes']) and np.array_equal(pos,record['address'])
    strict = votes!=0
    flat = y.reshape(-1,8)
    x = p.source.reshape(-1,8)
    for field,row in (('opened',pos),('swapped_keys',pos^strict.astype('i8')),('swapped_detail',pos^1)):
        np.testing.assert_array_equal(record[field],flat[row])
    value = dict(strict=int(strict.sum()),outputs_changed_by_keys=int(np.sum(strict&(
        flat[pos]!=flat[pos^1]).any(-1))),outputs_changed_by_detail=int((flat[pos]!=flat[pos^1]).any(-1).sum()))
    correct = (pos==truth)&strict
    accuracy = np.where(strict,correct.astype('f8'),.5)
    near = (flat[pos]==x[truth]).all(-1)
    far = (flat[pos^1]==x[truth]).all(-1)
    benefit = np.where(strict,near.astype('i8')-far,0)
    intact = (flat==x).all(-1)
    q = 16*np.arange(len(y))[:,None]+2*frame+truth%2
    good = intact[q]&intact[truth]&intact[truth^1]
    cases = {}
    for key,frames in CASES.items():
        rows = cases[key] = {}
        use = [np.isin(frame,list(frames))&(orientation==j) for j in range(2)]
        acc = interval(p.groups,accuracy,*use)
        diff = interval(p.groups,benefit,*use)
        for j,o in enumerate(ORDER):
            m = use[j]
            ok = correct[:,m]
            clean = good[:,m]
            assert m.sum()==8
            rows[o] = dict(n=int(ok.size),half_credit=acc[j],near_minus_far=diff[j],
                ties=int((~strict[:,m]).sum()),strict=float(ok.mean()),
                both=float((ok[:,::2]&ok[:,1::2]).mean()),opened_exact=float((ok&near[:,m]).mean()),
                intact=int(clean.sum()),intact_accuracy=float(accuracy[:,m][clean].mean()) if clean.any() else None,
                frames={str(f):float(accuracy[:,m&(frame==f)].mean()) for f in frames})
    forecast = {}
    for key,target in (('Order',p.order),('Consequence',p.consequence)):
        hit = record['forecast']==target
        forecast[key] = {k:[float(hit[:,f][:,:,ids].all(-1).mean()) for f in range(8)]
                         for k,ids in dict(exact=list(range(8)),actors=[1,6],first=[1],last=[6],
                                           object=[4]).items()}
    unique = len(set(map(bytes,record['keys'])))
    return dict(cases=cases,forecast=forecast,interventions=value,unique=unique),accuracy,frame,orientation


def paired(p,diff,frame,orientation):
    result = {}
    for key,frames in CASES.items():
        masks = [np.isin(frame,list(frames))&(orientation==j) for j in range(2)]
        result[key] = dict(zip(ORDER,interval(p.groups,diff,*masks),strict=True))
    return result


def passes(case,change):
    return (change['estimate']>=.10 and change['ci95'][0]>0 and
            all(r['half_credit']['estimate']>=.60 and r['half_credit']['ci95'][0]>.50
                and r['near_minus_far']['ci95'][0]>0 and all(v>.50 for v in r['frames'].values())
                for r in case.values()))


def audit(out,f257,f259,f265,cache):
    s = inputs(out,f257,f259,f265)
    score = load(out/'verified.json')
    assert score==load(out/'scores.json') and score['setup']==digest(out/'setup.json')
    assert load(out/'agreement.json')==dict(panels=2,arms=3,errors=0)
    panels,meta = build(f257,cache)
    assert meta==s['data'] and set(panels)=={'Familiar','New'}
    pieces = [bytes.fromhex(piece) for piece in load(f257/'pieces.json')]
    with np.load(out/'detail.npz') as z:
        bank = dict(z)
    with np.load(f265/'frozen.npz') as z:
        np.testing.assert_array_equal(z['text'],bank['text'])
    flags,matrix = {},{}
    for label,p in panels.items():
        roles(p,pieces)
        y = bank[label+'_read']
        detail(p,y,bank[label+'_target_check'],s['controls']['direct'][label])
        arms,a = {},{}
        for name in ARMS:
            path = out/f'{label}_{name}.npz'
            assert digest(path)==score['raw'][path.name]
            with np.load(path) as z:
                record = dict(z)
            if name=='Vector':
                np.testing.assert_array_equal(record['keys'],bank[label])
                np.testing.assert_array_equal(record['text'],bank['text'])
                np.testing.assert_array_equal(record['forecast'],y)
            else:
                with np.load(f265/(name+'.npz')) as z:
                    np.testing.assert_array_equal(record['text'],z['text'])
            arms[name],a[name],frame,order = recount(p,y,record)
        matrix[label] = a
        delta = paired(p,a['Consequence']-a['Order'],frame,order)
        assert score['panels'][label]==dict(arms=arms,paired=delta)
        flags[label] = {k:passes(arms['Consequence']['cases'][k],delta[k]['opposite']) for k in CASES}
    for name in ARMS:
        shift = matrix['New'][name]-matrix['Familiar'][name]
        assert paired(panels['Familiar'],shift,frame,order)==score['name_shift'][name]
    assert score['passes']==flags
    assert score['decision']==('success' if all(b for f in flags.values() for b in f.values()) else 'negative')
    print('Recounted 152,064 choices from bytes. Decision',score['decision'])


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))

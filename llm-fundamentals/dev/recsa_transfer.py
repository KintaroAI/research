"""F452. Frozen retrieval under different stories and breaks."""
import numpy as np
import torch
from recsa_near import gate,earlier,locator,ev,contrast,dist
import recsa_splice as splice
import recsa_partition as trees
import recsa_mentions as corpus
import recsa_trust as trust
from subword_common import stream,load

BASE = 360_000_000
SIZE = 384


def sample(panel,f257):
    rows,ids,q,tgt,cue,_ = panel
    chosen = np.setdiff1d(np.arange(len(rows)),dist.prompt.pick())
    assert len(chosen)==SIZE==len({rows[i]['doc'] for i in chosen})
    x = ids.cpu().numpy().reshape(512,2,1024)[chosen]
    a,b,y = [z.cpu().numpy()[::2][chosen] for z in (cue,q,tgt)]
    assert np.all(b-a>=60)
    pieces = [bytes.fromhex(v).rstrip().endswith((b'.',b'!',b'?')) for v in load(f257/'pieces.json')]
    rng = np.random.default_rng(4521)
    insert,flags = [],[]
    for i,(start,end) in enumerate(zip(a,b)):
        choices = np.arange(start+24,end-30)
        valid = [j for j in choices if pieces[x[i,0,j-1]]]
        insert.append(rng.choice(valid if valid else choices))
        flags.append(bool(valid))
    text = stream(f257,'train')[BASE:BASE+SIZE*15360].reshape(SIZE,15360)
    return dict(chosen=chosen,cue=a,q=b,tgt=y,ids=x,insert=np.array(insert),sentence=np.array(flags),text=text)


def history(data,name,check=False):
    gap = name.startswith('Gap')
    n = int(name[3:] if gap else name[4:])
    x,q,cue = dist.prompt.extend(data,n,gap)
    if check:
        assert (data['insert']>=data['cue']+24).all() and (data['insert']<=data['q']-31).all()
        for i,(pair,original) in enumerate(zip(x,data['ids'],strict=True)):
            k = data['insert'][i] if gap else 0
            text = data['text'][i,:n-1024]
            assert np.array_equal(pair, np.concatenate((original[:,:k],np.tile(text,(2,1)),original[:,k:]),1))
            assert np.array_equal(np.flatnonzero(pair[0]!=pair[1]),[cue[i]])
            if gap:
                assert np.array_equal(pair[0,-1024:],pair[1,-1024:])
    return x,q,cue


def search(x,q,model,lex,check=False):
    a,neighbors,z,b = corpus.panel(x,q,lex,check)
    near,v,ends = gate.panel(x,q,lex,check)
    k,h = [locator.embed(model,w,side)[0] for side,w in enumerate([neighbors,z])]
    def relevance(t,bounds):
        src = torch.as_tensor(np.repeat(np.arange(len(q)),np.diff(bounds)),device='cuda')
        return (t*h[src]).sum(1).cpu().numpy()
    remote = relevance(k,b)
    local = relevance(locator.embed(model,v,0)[0],ends)
    assert np.isfinite(remote).all() and np.isfinite(local).all()
    idx = locator.choose(dict(Learned=remote),b)
    out = dict(remote=remote,positions=a,borders=b,near=near,local=local,ends=ends,
               exact=idx['Learned'][:,0],wrong=idx['Shift'][:,0])
    return out,k.cpu().numpy(),h.cpu().numpy()


def lookup(d,k,h,check=False):
    ranks,cost = earlier.lookup(k,h,d['borders'],0,'Group')
    if check:
        for i,(a,b) in enumerate(zip(d['borders'][:-1],d['borders'][1:])):
            assert cost[i]<=16*int(b-a-1).bit_length()
            if i%48==0:
                tree = trees.levels(k[a:b],'Group',0)
                pos,_ = trees.search(tree,h[i],int(b-a))
                exact = np.argmax(k[a:b].astype('f8')@h[i])
                assert pos[0]==exact
    d.update(tree=ranks[:,0],work=cost)
    # The ranker's cosines used to blend are accumulated identically for both arms.
    return d


def positions(d):
    return {name:d['positions'][d[k]] for name,k in
            [('Copy','exact'),('Wrong','wrong'),('Tree','tree')]}


def weight(d,key):
    close = np.array([max(d['local'][a:b],default=-2.) for a,b in zip(d['ends'][:-1],d['ends'][1:])])
    saved = (d['remote'][d[key]].astype('f8')-close.astype('f8'))/.07/np.log(2)
    return np.where(np.diff(d['ends'])==0,200.,saved)


def read(model,pools,ids,targets):
    n = len(ids)
    return dist.prompt.evaluate(model,ids.astype('i8',copy=False),np.full(n,1023),np.full(n,967),targets,pools)['scores']


def combine(d,views):
    r,c = views['Recent'],views['Copy']
    raw,bounded = weight(d,'exact'),weight(d,'tree')
    s = trust.mix(r,c,raw[:,None])
    t = trust.mix(r,views['Tree'],bounded[:,None])
    return dict(views,Equal=trust.mix(r,c,0.),WrongEqual=trust.mix(r,views['Wrong'],0.),
                Relative=s,Bounded=t,Shift=trust.mix(r,c,np.roll(raw,len(r)//2)[:,None]),
                Local=np.where((raw>0)[:,None,None],c,r))


def summarize(table):
    report = {}
    for label,(cue,d,forecasts) in table.items():
        scores = {k:ev.wins(dict(scores=v)) for k,v in forecasts.items()}
        ref = 'WrongEqual' if label.startswith('Gap') else 'Copy'
        report[label] = dict(wins={k:int(v.sum()) for k,v in scores.items()},
            change={k:contrast(scores[k],scores[ref]) for k in ('Relative','Bounded')},
            hits={k:int((a//8==cue//8).sum()) for k,a in positions(d).items()},
            exact=int((positions(d)['Copy']==cue).sum()),remote=len(d['positions']),near=len(d['near']),
            queries=int(d['work'].sum()),empty=int((np.diff(d['ends'])==0).sum()),
            choices=int((weight(d,'exact')>0).sum()))
    for size in ('4096','16384'):
        a,b = [table[p+size][2] for p in ('Gap','Lead')]
        paired = {k:ev.wins(dict(scores=a[k]))+ev.wins(dict(scores=b[k])) for k in a}
        report['combined'+size] = {k:{ref:contrast(paired[k],paired[ref]) for ref in ('Equal','Shift')}
                                    for k in ('Relative','Bounded')}
    return report


def judge(summary):
    def status(clear,diffs,threshold):
        if not clear or min(x[0] for x in diffs)<threshold:
            return 'negative'
        return 'success' if min(x[1] for x in diffs)>0 else 'inconclusive'
    outcomes = {}
    compact = True
    for arm in ['Relative','Bounded']:
        keep = True
        for size in ('4096','16384'):
            for p,ref in [('Lead','Recent'),('Gap','Copy')]:
                row = summary[p+size]
                v = row['wins']
                keep &= 10*v[arm]>=9*v[ref]
                if size=='16384':
                    compact &= row['queries']*4<=row['remote'] and 10*v['Bounded']>=9*v['Relative']
        outcomes[arm] = dict(retain=status(keep,[summary[x+'4096']['change'][arm] for x in ['Lead','Gap']],30),
                             value=status(True,list(summary['combined4096'][arm].values()),15))
    return dict(outcomes,cost='success' if compact else 'negative')


def examples():
    arms = ['Relative','Bounded']
    row = dict(wins=dict(Relative=90,Bounded=81,Recent=100,Copy=100),queries=1,remote=4,
               change={k:[30,1,55] for k in arms})
    test = {v:row for v in ['Lead4096','Gap4096','Lead16384','Gap16384']}
    test['combined4096'] = dict(Relative=dict(Equal=[15,0,25]),Bounded=dict(Equal=[16,1,25]))
    assert judge(test)==dict(Relative=dict(retain='success',value='inconclusive'),
                            Bounded=dict(retain='negative',value='success'),cost='success')
    row['queries'] = 2
    assert judge(test)['cost']=='negative'
    assert contrast(np.ones(384),np.zeros(384))==[384,384.,384.]

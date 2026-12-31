"""F552. Check all centers and costs, independently traverse sampled banks on CPU."""
import hashlib
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest
from audit444 import walk
from audit543 import route
import recsa_contcheck as source
import recsa_contstory as src

EQ = np.testing.assert_array_equal
TOL = 2.e-11
ARMS = ('Grid','Visible','Fixed')


def close(a,b,tol=TOL):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0.)


def fp(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def decode(x):
    assert x.dtype==np.dtype('u2')
    return np.asarray(65536.*x,dtype=np.uint32).view(np.float32).astype(float)


def positions(x,lex,expected):
    literal = np.flatnonzero(lex['target'][x[:15743]]&lex['complete'][x[1:15744]])
    literal = literal[(literal>=24)&(literal<15720)]
    assert len(literal)==expected
    def regular(m):
        k = np.floor(24+(np.arange(m)+.5)*15696/m).astype(int)
        assert k.min()>=24 and k.max()<15720 and min(np.diff(k))>=8
        return k
    return dict(Word=literal,Grid=regular(expected),Visible=regular(expected),Fixed=regular(1024))


def search(group,x,lex,prior,bank):
    for i,row in enumerate(x):
        pos = positions(row,lex,prior['count'][i])
        for arm,records in bank.items():
            centers = pos[arm]
            at = records['at'][i].astype(int)
            which = np.searchsorted(centers,at)
            EQ(centers[which],at)
            assert records['count'][i]==len(centers)
            width = (len(centers)-1).bit_length()
            assert records['work'][i].max()<=16*width
            assert records['nodes'][i]==sum(min(2**j,len(centers)) for j in range(1,width+1))
            if i%256:
                continue
            key,q = records[f'key{i}'],records[f'query{i}']
            assert fp(key)==records['key_hash'][i] and fp(q)==records['query_hash'][i]
            assert len(key)==len(centers) and len(q)==128
            key,q = key.astype(float),q.astype(float)
            chosen,charges,nodes = route(key,q)
            EQ(which,chosen)
            EQ(charges,records['work'][i])
            assert nodes==records['nodes'][i]
            close((key[chosen]*q).sum(1),records['cos'][i])
            j = i//256
            literal,cost = walk(key,q[j],'Group',0)
            assert literal[0]==chosen[j] and cost==charges[j]
    EQ(bank['Visible']['query_hash'],bank['Fixed']['query_hash'])
    print(group,'all positions and 24 sample banks passed',flush=True)


def overlap(panel,lex,prior,bank,reported):
    density = {k:[] for k in reported}
    counter = {k:np.zeros(4,int) for k in reported}
    for i,x in enumerate(panel['Interrupted'][128:]):
        positions_by_arm = positions(x,lex,prior['count'][i])
        a,b = panel['source'][128+i]
        cue = panel['cue'][128+i]
        seen = {}
        for j in range(a,b-24):
            if lex['target'][x[j]] and lex['complete'][x[j+1]]:
                seen.setdefault(int(x[j]),set()).add(j//8)
        for name,p in positions_by_arm.items():
            groups = p//8
            starts = groups*8
            mask = (starts<b)&(starts+8>a)
            density[name].append(mask.mean())
            at = prior['at'][i,1] if name=='Word' else bank[name]['at'][i]
            picked = at.astype(int)//8
            assert mask.any() or name=='Word'
            indices = set(groups)
            exact,possible = 0,0
            for j in np.flatnonzero(cue>=0):
                truth = seen[panel['target'][128+i,j]]
                exact += int(picked[j] in truth)
                possible += int(bool(indices&truth))
            source_hits = ((picked*8<b)&(picked*8+8>a)).sum()
            counter[name] += [len(indices),source_hits,possible,exact]
    for name,row in reported.items():
        close(np.mean(density[name]),row['expected'])
        EQ(counter[name],[row[k] for k in ('unique','prefix','eligible','hits')])


def example(z,raw,prior,i,targets):
    assert fp(z)==raw['hash'][i]
    logits = decode(z)
    column = np.arange(128)
    values = logits[:,column,targets]
    EQ(values[0],prior['raw'][i,0])
    EQ(values[1:],decode(raw['raw'][i]))
    peak = logits.max(-1)
    EQ(peak[0],prior['peak'][i,0])
    EQ(peak[1:],decode(raw['peak'][i]))
    normal = np.logaddexp.reduce(logits,axis=-1)
    close(normal[0],prior['normal'][i,0])
    close(normal[1:],raw['normal'][i])
    mass = np.exp(logits-peak[...,None])
    p = mass/mass.sum(-1,keepdims=True)
    t = np.exp2(-.05)
    # The stored scale and normalization certify the unique positive root.
    scaled = np.maximum(t*p[:1],p[1:]*raw['scale'][i,:,:,None])
    close(scaled.sum(-1),1.)
    assert np.log2(p[:1]/scaled).max()<=.05+TOL
    EQ(scaled.argmax(-1),raw['top'][i,3:])
    EQ(p[1:].argmax(-1),raw['top'][i,:3])


def costs(raw,prior,y):
    for i in (0,1024):
        example(raw[f'z{i}'],raw,prior,i,y[i])
    assert raw['worst'].max()<=.05+TOL and raw['error'].max()<=TOL
    assert np.all((raw['scale']>0)&(raw['scale']<=1.))
    normal = raw['normal']
    likelihood = np.exp(decode(raw['raw'])-normal)
    base = np.exp(prior['raw'][:,0:1]-prior['normal'][:,0:1])
    protected = np.maximum(raw['scale']*likelihood,np.exp2(-.05)*base)
    top,best = raw['top'][:,:3],raw['top'][:,3:]
    r = np.exp(decode(raw['peak'])-normal)*raw['scale']
    a = np.exp(prior['peak'][:,0:1]-prior['normal'][:,0:1])*np.exp2(-.05)
    valid = ((top==best)&(r>=a-TOL))|((prior['top'][:,:1]==best)&(a>=r-TOL))
    assert valid.all()
    result = -np.log2(np.concatenate([likelihood,protected],axis=1))
    assert (result[:,3:]-prior['loss'][:,0:1]).max()<=.05+TOL
    assert len(set(raw['hash']))==2048
    return result


def interval(x,draw):
    totals = x.sum(1)
    return np.r_[x.mean(),np.quantile(totals[draw].sum(1)/x.size,[.025,.975])]


def reporting(report,prior,data,panels,loc):
    y = panels['target'][128:]
    repeated = panels['cue'][128:]>=0
    draws = np.random.default_rng(5521).integers(2048,size=(5000,2048))
    results = {}
    for group in src.GROUPS:
        raw = data[group]
        original = prior[group]
        value = costs(raw,original,y)
        base = original['loss'][:,0]
        correct = original['top'][:,0]==y
        gains = results[group] = {}
        prev = None
        for j,name in enumerate(('Word',*ARMS)):
            observed = report[group][name]
            index = loc[group][name] if j else original
            assert index['work'].sum()==observed['work'] and index['nodes'].sum()==observed['nodes']
            assert index['count'].sum()==observed['centers']
            at = index['at'] if j else index['at'][:,1]
            assert (at//8==original['at'][:,1]//8).sum()==observed['agrees']
            for delta,k in enumerate(('raw','floor')):
                if name=='Word':
                    ix = 2+2*delta
                    v,top = original['loss'][:,ix],original['top'][:,ix]
                else:
                    ix = j-1+3*delta
                    v,top = value[:,ix],raw['top'][:,ix]
                g = base-v
                row = observed[k]
                close(interval(g,draws),row['saved'])
                close(g[repeated].mean(),row['repeated'])
                close(g[~repeated].mean(),row['other'])
                close(-g.min(),row['worst'])
                assert (g<-.05-TOL).sum()==row['over']
                assert (g.sum(1)<0).sum()==row['stories']
                first = top==y
                assert first.sum()==row['first']
                assert (correct&~first).sum()==row['lost']
                assert (~correct&first).sum()==row['fixed']
            gains[name] = g
            if prev is not None:
                close(interval(g-prev,draws),observed['previous'])
            prev = g
    gain = results['Interrupted']
    reference = gain['Word']-results['Removed']['Word']
    for k in ARMS:
        rec = report['criteria'][k]
        signal = gain[k]-results['Removed'][k]
        close(interval(signal,draws),rec['source'])
        close(interval(signal-.7*reference,draws),rec['specific'])
        close(interval(gain[k]-.7*gain['Word'],draws),rec['margin'])
        close(signal.mean()/reference.mean(),rec['source_ratio'])
        close(gain[k].mean()/gain['Word'].mean(),rec['gain_ratio'])
        work = max(report[p][k]['work']/report[p]['Word']['work'] for p in src.GROUPS)
        close(work,rec['work_ratio'])
        neg = [report[p][k]['floor']['saved'] for p in ('Intact','Removed')]
        def verdict(miss,doubt):
            return 'negative' if miss else 'inconclusive' if doubt else 'success'
        assert rec['decision']==dict(
            retention=verdict(min(rec['gain_ratio'],rec['source_ratio'])<.8,
                              min(rec['margin'][1],rec['specific'][1])<=0),
            safety=verdict(min(v[0] for v in neg)<-.001,min(v[1] for v in neg)<-.001),
            work=verdict(work>1.05,False))
    assert report['decision']==report['criteria']['Fixed']['decision']


def main(out,root):
    report = load(out/'verified.json')
    assert report==load(out/'scores.json') and report['setup']==digest(out/'setup.json')
    cfg = load(out/'setup.json')
    assert all(v['value']==0 for v in cfg['observations'])
    for k,h in cfg['code'].items():
        assert digest(src.HERE/(k+'.py'))==h
    assert digest(out/'pilot.npz')==cfg['pilot']
    for k,h in report['files'].items():
        assert digest(out/k)==h
    old = root/'exp_00543/001_continuous'
    assert digest(old/'verified.json')==cfg['f543']
    panels = dict(np.load(old/'panel.npz'))
    lex = dict(np.load(root/src.F534/'lex.npz'))
    assert source.check(old,root,panels,lex)==cfg['support']
    prior,chosen,data = {},{},{}
    for p in src.GROUPS:
        with np.load(old/(p+'-scores.npz')) as saved:
            prior[p] = {k:saved[k] for k in ('loss','at','top','normal','raw','peak','work','nodes','count')}
        data[p] = dict(np.load(out/(p+'-outputs.npz')))
        if p!='Intact':
            selected = chosen[p] = {k:dict(np.load(out/(p+'-'+k+'.npz'))) for k in ARMS}
            search(p,panels[p][128:],lex,prior[p],selected)
    chosen['Intact'] = chosen['Removed']
    overlap(panels,lex,prior['Interrupted'],chosen['Interrupted'],report['Interrupted'])
    reporting(report,prior,data,panels,chosen)
    print('F552 CPU audit passed, including reconstructed probabilities and all decisions',flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:3]))

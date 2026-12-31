"""F543. CPU recount of exposures, search, decisions and scores without reader inference."""
import sys
from pathlib import Path
import hashlib
import numpy as np

from audit257 import digest,load
from audit444 import walk
import recsa_contstory as src
import recsa_contcheck as check
import recsa_partition as binary
from recsa_protect import factors,apply,probability,TOL

EQ = np.testing.assert_array_equal
TOTAL = 2048
Q = 128


def close(x,y,tol=TOL):
    np.testing.assert_allclose(x,y,atol=tol,rtol=0.)


def pilot(out,cfg,panel):
    assert digest(out/'pilot.npz')==cfg['pilot']
    data = dict(np.load(out/'pilot.npz'))
    i = np.flatnonzero((panel['cue'][:128]>=0).any(1))[:64]
    EQ(i,data['docs'])
    j = (panel['cue'][i]>=0).argmax(1)
    EQ(data['q'],j+16256)
    EQ(data['pos'],panel['cue'][i,j])
    EQ(data['y'],panel['target'][i,j])

    def score(z,y):
        p = probability(z)
        return -np.log2(p[np.arange(len(y)),y])

    for key in ('Base','Wrong'):
        gain = (score(data[key],data['y'])-score(data['TrueGroup'],data['y'])).mean()
        assert gain>=.10
        close(gain,cfg['oracle'][key])
    for group in src.GROUPS:
        for k,arm in enumerate(['Age4','Scan','Tree']):
            a,b = data[group+'_fast'][k],data[group+'_'+arm]
            y = panel['target'][0]
            row = cfg['drift'][group][arm]
            delta = np.abs(score(a,y)-score(b,y))
            close(delta.mean(),row['mean_cost'])
            assert row['max']==np.max(np.abs(a-b))<=.25 and row['mean_cost']<=.002
            assert row['first']==(a.argmax(1)==b.argmax(1)).sum()==128


def route(k,q):
    # Independently expand live children in node order and count unpadded
    # comparisons. Retain tie order with stable sorting on the ordered IDs.
    levels,rows = binary.levels(k,'Group',0)
    active = np.zeros((Q,1),int)
    counts = np.zeros(Q,int)
    for children,reps in levels:
        ids = np.sort(children[active].reshape(Q,-1),axis=1)
        score = np.einsum('rci,ri->rc',reps[ids],q)
        score[ids<0] = -np.inf
        counts += (ids>=0).sum(1)
        order = np.argsort(-score,axis=1,kind='stable')
        active = np.take_along_axis(ids,order[:,:8],axis=1)
    return rows[active[:,0]],counts,sum(len(v) for _,v in levels)


def search(out,group,panel,lex,result):
    x = panel[group][128:]
    for i in range(0,TOTAL,32):
        archive = dict(np.load(out/f'{group}-{i:04d}.npz'))
        assert archive['borders'][0]==0 and archive['borders'][-1]==len(archive['key'])
        for k in ('count','levels','nodes','at','cos','work'):
            EQ(result[k][i:i+32],archive[k])
        for j in range(32):
            a,b = archive['borders'][j:j+2]
            row = x[i+j,:15744]
            candidates = np.flatnonzero(lex['target'][row[:-1]]&lex['complete'][row[1:]])
            positions = candidates[(candidates>=24)&(candidates<=15719)]
            EQ(archive['pos'][a:b],positions)
            k = archive['key'][a:b].astype('f8')
            q = archive['query'][j].astype('f8')
            assert len(k)==len(positions)==archive['count'][j]
            close(np.linalg.norm(k,axis=1),1.,2.e-6)
            close(np.linalg.norm(q,axis=1),1.,2.e-6)
            selection,cost,nodes = route(k,q)
            assert nodes==archive['nodes'][j] and (len(k)-1).bit_length()==archive['levels'][j]
            EQ(selection,archive['chosen'][j,1])
            EQ(cost,archive['work'][j])
            # BLAS can resolve exact duplicates in different orders.
            matrix = q@k.T
            exact = archive['chosen'][j,0]
            close(matrix.max(1),matrix[np.arange(Q),exact])
            if j==0:
                first,amount = walk(k,q[i%Q],'Group',0)
                assert first[0]==selection[i%Q] and amount==cost[i%Q]
            for method,which in enumerate([exact,selection]):
                EQ(positions[which],archive['at'][j,method])
                close(matrix[np.arange(Q),which],archive['cos'][j,method])
        if (i+32)%512==0:
            print(group,'audit search',i+32,flush=True)


def example(z,records,i):
    # Stored bfloat16 outputs are losslessly expanded to float32 on disk.
    words = np.ascontiguousarray(z).view('u4')
    assert np.all((words&65535)==0)
    sha = hashlib.sha256((words>>16).astype('<u2')).hexdigest()
    assert sha==records['hash'][i]
    p = [probability(x) for x in z]
    close(np.logaddexp.reduce(z.astype('f8'),axis=-1),records['normal'][i])
    EQ(z.max(-1),records['peak'][i])
    EQ(z.argmax(-1),records['top'][i,:3])
    for j,r in enumerate(p[1:]):
        a = p[0]
        c = factors(a,r,[.05])[.05]['Floor']
        close(c,records['scale'][i,j])
        protected = apply(a,r,'Floor',.05,c)
        EQ(protected.argmax(1),records['top'][i,3+j])
        close(protected.sum(1),1.)
        close(np.max(np.log2(a/protected),axis=1),records['worst'][i,j])


def scores(records,y):
    normal = records['normal']
    raw = (normal-records['raw'])/np.log(2.)
    peak = (normal-records['peak'])/np.log(2.)
    charge = -np.log2(records['scale'])
    bounded = np.minimum(.05+raw[:,:1],charge+raw[:,1:])
    close(records['loss'],np.concatenate([raw,bounded],axis=1))
    top = records['top']
    old,candidate = peak[:,:1]+.05,peak[:,1:]+charge
    base = top[:,:1]
    new = top[:,1:3]
    allowed = ((top[:,3:]==base)&(old<=candidate+TOL))|((top[:,3:]==new)&(candidate<=old+TOL))
    assert allowed.all()
    assert records['worst'].max()<=.05+TOL and records['error'].max()<=TOL
    for i,z in enumerate(records['sample']):
        j = i*512
        example(z,records,j)
        EQ(z[:,np.arange(128),y[j]],records['raw'][j])


def event_hits(panel,lex,selected):
    mask = np.zeros(selected.shape,bool)
    for i,j in np.argwhere(panel['cue'][128:]>=0):
        y = panel['target'][i+128,j]
        a,b = panel['source'][i+128]
        x = panel['Interrupted'][i+128]
        for arm,k in enumerate(selected[i,:,j]):
            p = np.arange(k//8*8,k//8*8+8)
            valid = (p>=a)&(p+24<b)&(x[p]==y)&lex['complete'][x[p+1]]
            mask[i,arm,j] = valid.any()
    return mask


def outcomes(report,panels,data,hit):
    y = panels['target'][128:]
    repeat = panels['cue'][128:]>=0
    held = panels['held'][128:]
    assert repeat.sum()==report['repeats'] and held.sum()==report['held']
    ix = np.random.default_rng(5432).integers(2048,size=(5000,2048))

    def interval(x):
        totals = x.sum(1)
        points = totals[ix].sum(1)/x.size
        return np.r_[x.sum()/x.size,np.quantile(points,[.025,.975])]

    delta = {}
    for group in src.GROUPS:
        v = data[group]
        detail = report[group]
        assert detail['nodes']==v['nodes'].sum()
        assert detail['tree']==v['work'].sum() and detail['scan']==v['count'].sum()*128
        assert detail['agreement']==(v['at'][:,0]//8==v['at'][:,1]//8).sum()
        assert len(set(v['hash']))==TOTAL
        scores(v,y)
        change = v['loss'][:,:1]-v['loss']
        delta[group] = change
        base = v['top'][:,0]==y
        for i,arm in enumerate(['Age4','Scan','Tree','ScanFloor','TreeFloor']):
            row = detail[arm]
            g = change[:,i]
            close(interval(g),row['saved'])
            close(v['loss'][:,i].mean(),row['bits'])
            close(g[repeat].mean(),row['repeat'])
            close(g[~repeat].mean(),row['other'])
            close(g[held].mean(),row['held'])
            close(g[repeat&~held].mean(),row['familiar'])
            close(-g.min(),row['max'])
            assert row['harmed']==(g<0).sum() and row['over']==(g<-.05-TOL).sum()
            assert row['stories_harmed']==(g.sum(1)<0).sum()
            first = v['top'][:,i]==y
            assert first.sum()==row['first']
            assert (base&~first).sum()==row['lost'] and (~base&first).sum()==row['fixed']
            if group=='Interrupted' and i:
                m = hit[:,(i-1)%2]
                assert row['hits']==m.sum() and row['held_hits']==(m&held).sum()
                close(g[m].sum()/g.size,row['from_hits'])
    main = delta['Interrupted']
    primary = interval(main[:,4])
    controls = np.array([interval(delta[k][:,4]) for k in ('Removed','Intact')])
    difference = interval(main[:,4]-delta['Removed'][:,4])
    relative = interval(main[:,4]-.5*main[:,3])
    close(difference,report['paired'])
    close(relative,report['half'])
    scan = main[:,3].mean()
    def verdict(fail,doubt):
        return 'negative' if fail else 'inconclusive' if doubt else 'success'
    expected = dict(deployment=verdict(primary[0]<.001 or controls[:,0].min()<-.001,
                                       primary[1]<=0 or controls[:,1].min()<-.001),
                    evidence=verdict(difference[0]<.0005 or main[:,4][repeat].mean()<.05,difference[1]<=0),
                    budget=verdict(any(report[g]['tree']*5>report[g]['scan'] for g in src.GROUPS)
                                   or (scan>=.001 and primary[0]<.65*scan),scan<.001 or relative[1]<=0))
    assert expected==report['decision']


def main(out,root):
    report = load(out/'verified.json')
    assert report==load(out/'scores.json') and report['setup']==digest(out/'setup.json')
    cfg = load(out/'setup.json')
    assert all(x['value']==0 for x in cfg['observations'])
    for module,h in cfg['code'].items():
        assert digest(src.HERE/(module+'.py'))==h
    for name,h in report['files'].items():
        assert digest(out/name)==h
    panel = dict(np.load(out/'panel.npz'))
    lex = dict(np.load(root/src.F534/'lex.npz'))
    assert check.check(out,root,panel,lex)==cfg['support']
    pilot(out,cfg,panel)
    records = {k:dict(np.load(out/(k+'-scores.npz'))) for k in src.GROUPS}
    for group in ('Interrupted','Removed'):
        search(out,group,panel,lex,records[group])
    for k in ('count','levels','nodes','at','cos','work'):
        EQ(records['Removed'][k],records['Intact'][k])
    hits = event_hits(panel,lex,records['Interrupted']['at'])
    EQ(hits,np.load(out/'hits.npz')['hits'])
    outcomes(report,panel,records,hits)
    print('F543 full CPU audit passed',flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:3]))

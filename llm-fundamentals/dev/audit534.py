"""F534. No GPU required for support, schedule, shortlists and next-word decisions."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest
import recsa_wordcheck as source
import recsa_wordbank as bank

eq = np.testing.assert_array_equal


def close(x,y,tol=1.e-10):
    np.testing.assert_allclose(x,y,rtol=0,atol=tol)


def mines(out,report,d,text):
    path = out/'mining.npz'
    assert report['mined']==digest(path)
    data = dict(np.load(path))
    h,k,draw,order = [data[t] for t in ('h','k','draw','order')]
    rng = np.random.default_rng(5341)
    for part in order.reshape(8,-1):
        eq(part,rng.permutation(65536))
    close(np.linalg.norm(h,axis=1),1.,2.e-6)
    close(np.linalg.norm(k,axis=1),1.,2.e-6)
    pools = [np.flatnonzero(d['kind']==kind) for kind in (0,1)]
    for i in range(4096):
        for j in (0,1):
            ix = pools[j][rng.choice(len(pools[j]),512,replace=False)]
            eq(draw[i,j],ix)
            use = d['positive'][order[i]]==j
            if not use.any():
                continue
            questions = h[order[i,use]]
            high = (questions@k[ix].T).max(1)
            chosen = data['Hard'][i,use]
            assert np.isin(chosen,ix).all()
            close(high,(questions*k[chosen]).sum(1),2.e-6)
            close(high,data['Hard_cos'][i,use],2.e-6)
    eq(data['Random'],draw[np.arange(4096)[:,None],d['positive'][order].astype(int),
                           rng.integers(512,size=order.shape)])
    centers = text[d['pairs'][order,0]]
    for arm in ('Random','Hard'):
        sel = data[arm]
        eq(d['kind'][sel],d['positive'][order])
        for begin in range(0,4096,64):
            sl = slice(begin,begin+64)
            close((h[order[sl]]*k[sel[sl]]).sum(2),data[arm+'_cos'][sl],2.e-6)
        offsets = d['offset'][sel]
        info = report['mining'][arm]
        assert info['different_positions']==len(np.unique(offsets))
        assert info['same_word']==(text[offsets]==centers).sum()
        close(info['similarity'],data[arm+'_cos'].mean())
        log = report['training'][arm]
        path = out/(arm+'-training.npz')
        assert digest(path)==log['log']
        with np.load(path) as rows:
            assert np.isfinite(rows['history']).all() and rows['history'].shape==(4096,2)
            assert (rows['history']>0).all() and rows['validation'][1]>=.05
            eq(rows['validation'],log['validation'])
            t = np.arange(1,4097)
            rate = np.where(t<=128,t/128,.55+.45*np.cos(np.pi*(t-128)/3968))
            close(rows['rate'],rate*.0001,1.e-11)
        assert log['weights']==[digest(out/f'{arm}-{j}.pt') for j in (512,1024,2048,3072,4096)]
    print('F534 all training and competing draws passed',flush=True)


def placement(p):
    # Query block 127 minus its previous four exact blocks. The preceding
    # 123 blocks appear from largest dyadic cover to smallest, 16 means each.
    ends = np.cumsum(np.repeat([512,256,128,64,16,8],16))
    assert ends[-1]==123*128
    src = p//8*8
    parent = np.searchsorted(ends,src,side='right')
    return np.column_stack((src,np.full(len(p),16254),np.where(src<ends[-1],parent,-1)))


def read(raw,targets,cue,picks):
    z = raw['logits']
    assert z.shape[1]==10000 and np.isfinite(z).all()
    denom = np.logaddexp.reduce(z.astype('f8'),axis=1)
    first = np.argmax(z,axis=1)
    n = len(targets)
    addresses = dict(Age4=np.tile([0,16254,-1],(n,1)))
    if cue is not None:
        addresses.update(TrueGroup=placement(cue),Wrong=placement(cue^64))
    addresses.update({k:placement(p) for k,p in picks.items()})
    seen = {}
    cost,correct = {},{}
    for name,addr in addresses.items():
        eq(raw[name+'_address'],addr)
        idx = raw[name+'_idx']
        for j,(a,b,c) in enumerate(addr):
            key = (j,a,b,c) if c>=0 else (j,None)
            assert seen.setdefault(key,len(seen))==idx[j]
        cost[name] = (denom[idx]-z[idx,targets])/np.log(2.)
        correct[name] = first[idx]==targets
    assert len(seen)==len(z)
    return cost,correct


def uncertainty(delta,total):
    data = delta.reshape(3,16,-1)
    row = data.sum(2) if total else data.mean(2)
    draw = np.random.default_rng(5342).integers(16,size=(5000,3,16))
    by_class = [row[i,draw[:,i]] for i in range(3)]
    simulated = np.stack(by_class,1).sum((1,2))
    if not total:
        simulated /= 48
    point = delta.sum() if total else delta.mean()
    return np.r_[point,np.quantile(simulated,[.025,.975])]


def rankings(raw,x,lex,methods,weight):
    positions,b = raw['pos'],raw['borders']
    assert b[0]==0 and b[-1]==len(positions)==len(raw['key'])
    for i,row in enumerate(x):
        sl = slice(b[i],b[i+1])
        pos = positions[sl]
        s = np.flatnonzero(lex['target'][row[:-1]]&lex['complete'][row[1:]])
        eq(pos,s[(s>=24)&(s<=15870)])
        k = row[pos[:,None]+np.r_[-24:0,1:25]]
        q = row[-33:-1]
        eq(raw['key'][sl],np.where(lex['labels'][k],10000,k))
        eq(raw['query'][i],np.where(lex['labels'][q],10000,q))
        for method in methods:
            scores = raw[method+'_score'][sl]
            assert np.isfinite(scores).all()
            eq(np.lexsort((pos,-scores))[:8]+b[i],raw[method+'_rank'][i])
            if method=='Lexical':
                # A literal, independently normalized bag for the top two.
                def features(v):
                    y = np.bincount(v,minlength=10001)*weight
                    return y/max(1.e-12,np.linalg.norm(y))
                top = raw['Lexical_rank'][i,:2]
                h = features(raw['query'][i])
                close([h@features(raw['key'][r]) for r in top],raw['Lexical_score'][top])
    return {k:positions[raw[k+'_rank'][:,0]] for k in methods}


def audit_group(out,group,panel,lex,result,w):
    sl = dict(Transfer=slice(96,480),Familiar=slice(480,672),
              Absent=slice(96,480),Singleton=slice(672,768))[group]
    has = group in ('Transfer','Familiar')
    ids = panel['absent'] if group=='Absent' else panel['ids'][sl]
    target = panel['target'][sl]
    cue = panel['cue'][sl] if has else None
    file = out/(group+'.npz')
    assert digest(file)==result['raw']
    raw = dict(np.load(file))
    assert result['comparisons']==len(raw['pos'])
    methods = ['Name','Random','Hard','Lexical'] if has else ['Hard']
    picks = rankings(raw,ids,lex,methods,w)
    cost,first = read(raw,target,cue,picks)
    for name,z in cost.items():
        row = result['reader'][name]
        close(row['bits'],z.mean())
        close(row['role'],z.reshape(3,-1).mean(1))
        assert row['first']==first[name].sum()
        eq(row['first_role'],first[name].reshape(3,-1).sum(1))
        if name!='Age4':
            change = cost['Age4']-z
            close(result['vsAge4'][name]['overall'],uncertainty(change,False))
            close(result['vsAge4'][name]['classes'],change.reshape(3,-1).mean(1))
        if name!='Hard':
            close(result['vsHard'][name]['overall'],uncertainty(z-cost['Hard'],False))
    close(result['harm']['overall'],uncertainty(cost['Hard']-cost['Age4'],False))
    if not has:
        return
    hit = {}
    for name,p in picks.items():
        table = result['hits'][name]
        hit[name] = p//8==cue//8
        assert np.sum(p==cue)==table['exact']
        assert hit[name].sum()==table['hit']
        eq(hit[name].reshape(3,-1).sum(1),table['role'])
        assert ((ids[np.arange(len(ids)),p]==target)&~hit[name]).sum()==table['other']
        groups = raw['pos'][raw[name+'_rank']]//8
        assert np.any(groups==cue[:,None]//8,1).sum()==table['eight']
        eq(raw[name+'_idx'][hit[name]],raw['TrueGroup_idx'][hit[name]])
    for name in ('Name','Lexical','Random'):
        close(result['access'][name]['overall'],uncertainty(hit['Hard']*1-hit[name],True))


def main(out,root,cache):
    cfg,report = [load(out/(k+'.json')) for k in ('setup','verified')]
    assert report['setup']==digest(out/'setup.json')
    assert cfg['manifest']==digest(cache/'manifest.json')
    assert cfg['source']==digest(out/'source.json')
    for k,v in cfg['code'].items():
        assert digest(bank.HERE/(k+'.py'))==v
    for k,v in load(out/'source.json')['files'].items():
        assert digest(out/k)==v
    lex,d,panel = [dict(np.load(out/(k+'.npz'))) for k in ('lex','train','panel')]
    text = np.memmap(bank.path(root,257)/'train.bin',mode='r',dtype='<u2')
    for k,v in bank.vocabulary(root,text).items():
        eq(lex[k],v)
    source.check(out,root,lex,d,panel,text)
    assert cfg['pilot']==digest(out/'pilot.npz')
    pilot,_ = read(dict(np.load(out/'pilot.npz')),panel['target'][:96],panel['cue'][:96],{})
    passed = True
    for name in ('Age4','Wrong'):
        gain = pilot[name]-pilot['TrueGroup']
        result = np.r_[gain.mean(),gain.reshape(3,-1).mean(1)]
        close(result,cfg['oracle'][name])
        passed &= (result[0]>=.1 and min(result[1:])>0)
    if not passed:
        assert report['decision']=='blocked' and not (out/'mining.npz').exists()
        print('F534 separately confirmed the reader blocker')
        return
    assert report==load(out/'scores.json') and all(row['value']==0 for row in cfg['observations'])
    mines(out,report,d,text)
    counts = np.zeros(10001)
    for k in d['key'][:65536]:
        counts[np.unique(k)] += 1
    weight = np.log(65537/(counts+1))+1
    weight[10000] = 0
    for group in ('Transfer','Familiar','Absent','Singleton'):
        audit_group(out,group,panel,lex,report[group],weight)
    main = report['Transfer']
    controls = np.array([main['access'][k]['overall'] for k in ('Name','Lexical')])
    utility = main['vsAge4']['Hard']
    loss = np.array([report[k]['harm']['overall'] for k in ('Absent','Singleton')])
    def classify(point,clear):
        return 'success' if point and clear else 'inconclusive' if point else 'negative'
    assert report['decision']==dict(access=classify(np.all(controls[:,0]>=12),np.all(controls[:,1]>0)),
            utility=classify(utility['overall'][0]>=.10 and min(utility['classes'])>=0,utility['overall'][1]>0),
            safety=classify(np.all(loss[:,0]<=.05),np.all(loss[:,2]<=.05)))
    print('F534 CPU source, mining, ranking and reader audit passed',flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))

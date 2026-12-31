"""F577. CPU audit of sources, ranking, selectors, mixture and paired decisions."""
from pathlib import Path
import sys
import numpy as np
from audit257 import load,digest
from audit543 import route
from audit552 import EQ,TOL,fp,decode,close,interval
from audit568 import unpack
import recsa_contcheck as source
import recsa_contstory as src

LIMIT = np.log2(3/(1+2**.95))
ARMS = ('Full','Value','Shift')


def check_search(bank,previous):
    at = bank['at'].astype(int)
    positions = 24+np.floor((np.arange(1024)+.5)*15696/1024).astype(int)
    assert np.isin(at,positions).all()
    EQ(bank['work'],126)
    EQ(bank['nodes'],2046)
    EQ(bank['count'],1024)
    EQ(previous['address'],at[:,::32])
    EQ(previous['key_hash'],bank['key_hash'])
    EQ(previous['query_hash'],bank['old_hash'])
    for i in range(0,len(at),256):
        k,q = bank['key'+str(i)],bank['query'+str(i)]
        assert fp(k)==bank['key_hash'][i] and fp(q)==bank['query_hash'][i]
        assert fp(q[::32])==bank['old_hash'][i]
        ix,work,nodes = route(k.astype(float),q.astype(float))
        EQ(work,126)
        EQ(positions[ix],at[i])
        assert nodes==2046
    return at


def verify_examples(data,at,y):
    for i in (0,1024):
        v = decode(data['v'+str(i)])
        assert v.shape==(4,4,8,32,64)
        val = (v*v).sum(-1).reshape(4,4,8,8,4)
        win = val.argmax(-1)
        win[:,:,at[i,:8]>=15360] = 0
        EQ(unpack(data['offset'][i,:,:,:8]),win)
        z = data['z'+str(i)]
        assert fp(z)==data['hash'][i]
        logits = decode(z)
        EQ(logits.max(-1),decode(data['peak'][i]))
        EQ(logits[:,np.arange(128),y[i]],decode(data['raw'][i]))
        close(np.logaddexp.reduce(logits,axis=-1),data['normal'][i])
        p = np.exp(logits-logits.max(-1,keepdims=True))
        p /= p.sum(-1,keepdims=True)
        floor = np.maximum(p[:1]*2**(-.05),p[1:]*data['scale'][i,:,:,None])
        mixed = floor+(p[:1]-floor)/3
        close(mixed.sum(-1),1.)
        close(floor.sum(-1),1.)
        assert np.log2(p[:1]/floor).max()<=.05+TOL
        assert np.log2(p[:1]/mixed).max()<=LIMIT+TOL
        EQ(np.concatenate([p,floor,mixed],axis=0).argmax(-1),data['top'][i])


def prices(r):
    assert (r['error']<=TOL).all() and (r['mixed_error']<=TOL).all()
    assert r['worst'].max()<=.05+TOL and r['mixed_worst'].max()<=LIMIT+TOL
    assert np.all((r['scale']>0)&(r['scale']<=1.))
    p = np.exp(decode(r['raw'])-r['normal'])
    q = np.maximum(p[:,1:]*r['scale'],p[:,:1]*2**(-.05))
    mixed = q+(p[:,:1]-q)/3
    cost = -np.log2(np.concatenate([p,q,mixed],axis=1))
    assert (cost[:,4:7]-cost[:,:1]).max()<=.05+TOL
    assert (cost[:,7:]-cost[:,:1]).max()<=LIMIT+TOL
    assert len(set(r['hash']))==2048
    return cost


def outcomes(report,raw,panel):
    y = panel['target'][128:]
    repeated = panel['cue'][128:]>=0
    draw = np.random.default_rng(5771).integers(2048,size=(5000,2048))
    gains = {}
    for g,data in raw.items():
        cost = prices(data)
        base = cost[:,0]
        correct = data['top'][:,0]==y
        close(base.mean(),report[g]['baseline'])
        assert correct.sum()==report[g]['first']
        current = gains[g] = {}
        for j in range(9):
            name = ('Raw','Floor','Mix')[j//3]+ARMS[j%3]
            x = current[name] = base-cost[:,j+1]
            row = report[g][name]
            close(interval(x,draw),row['saved'])
            close(-x.min(),row['worst'])
            close(x[repeated].mean(),row['repeated'])
            close(x[~repeated].mean(),row['other'])
            assert (x.sum(1)<0).sum()==row['stories']
            assert (x<-.05-TOL).sum()==row['over']
            ok = data['top'][:,j+1]==y
            assert ok.sum()==row['first']
            assert (ok&~correct).sum()==row['fixed']
            assert (~ok&correct).sum()==row['lost']
    x = gains['Interrupted']
    b = {name:x[name]-gains['Removed'][name] for name in x}
    for name,v in b.items():
        close(interval(v,draw),report['source'][name])
    r = report['criteria']
    a,f,s = 'MixValue','FloorFull','MixShift'
    close(x[a].mean()/x[f].mean(),r['gain_ratio'])
    close(b[a].mean()/b[f].mean(),r['source_ratio'])
    pairs = dict(margin=x[a]-.7*x[f],specific=b[a]-.7*b[f],shift=x[a]-x[s],
                 shift_source=b[a]-b[s],full=x[a]-x['MixFull'],unmixed=x['FloorValue']-x[f])
    for name,v in pairs.items():
        close(interval(v,draw),r[name])
    def label(miss,unclear):
        return 'negative' if miss else 'inconclusive' if unclear else 'success'
    controls = [report[g][a]['saved'] for g in ('Removed','Intact')]
    assert report['decision']==dict(
        retention=label(r['gain_ratio']<.8 or r['source_ratio']<.8,min(r['margin'][1],r['specific'][1])<=0),
        selection=label(min(r['shift'][0],r['shift_source'][0])<.005,min(r['shift'][1],r['shift_source'][1])<=0),
        safety=label(any(v[0]<-.001 for v in controls),any(v[1]<-.001 for v in controls)))


def main(out,root):
    cfg = load(out/'setup.json')
    report = load(out/'verified.json')
    f558 = root/'exp_00558/001_protected'
    assert digest(f558/'verified.json')==cfg['f558']
    assert digest(root/'exp_00568/001_headcache/verified.json')==cfg['f568']
    assert report==load(out/'scores.json') and report['setup']==digest(out/'setup.json')
    assert cfg['pilot']==digest(out/'pilot.npz') and all(v['value']==0 for v in cfg['observations'])
    for file,h in cfg['code'].items():
        assert digest(src.HERE/(file+'.py'))==h
    for file,h in report['files'].items():
        assert digest(out/file)==h
    panel = dict(np.load(f558/'panel.npz'))
    lex = dict(np.load(root/src.F534/'lex.npz'))
    assert source.check(f558,root,panel,lex)==cfg['support']
    f543 = root/'exp_00543/001_continuous'
    documents = {r['doc'] for r in load(f543/'rows.json')}
    assert documents.isdisjoint(r['doc'] for r in load(f558/'rows.json'))
    assert set(map(bytes,np.load(f543/'panel.npz')['target'])).isdisjoint(map(bytes,panel['target']))
    raw = {}
    for tag in src.GROUPS:
        bank = 'Removed' if tag=='Intact' else tag
        lookup = dict(np.load(out/(bank+'-search.npz')))
        with np.load(f558/(tag+'.npz')) as old:
            at = check_search(lookup,old)
        data = raw[tag] = dict(np.load(out/(tag+'-outputs.npz')))
        assert not data['offset'].transpose(0,3,1,2,4)[at>=15360].any()
        verify_examples(data,at,panel['target'][128:])
    outcomes(report,raw,panel)
    print('F577 CPU audit passed. Histories, addresses, prices, sample selectors, mixture and decisions agree.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:3]))

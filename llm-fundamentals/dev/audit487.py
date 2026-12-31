"""F487. Independent reconstruction of practice, packed payloads and paired evidence."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

from audit418 import arrays, check_intervals, digest, load, same
from audit453 import verdict, ORDER
from audit463 import pairs, read14
from audit469 import predictions

eq = np.testing.assert_array_equal


def practice(corpus,root,out,cfg,cases,pieces):
    x = np.memmap(corpus/'train.bin',mode='r',dtype='<u2')
    held = set(arrays(root/'exp_00440/001_courier/inputs.npz')['held'])
    illegal = np.array([i in held or b'\n\n' in p for i,p in enumerate(pieces)])
    left = np.array([p.endswith(b'\n') for p in pieces])
    right = np.array([p.startswith(b'\n') for p in pieces])
    forbidden = {bytes(row[:8]) for caseset in cases for row in caseset[:,:192].reshape(-1,48)}
    selected = []
    total = 0
    for start in range(212000000,len(x)-213,1<<22):
        stop = min(start+(1<<22),len(x)-213)
        part = x[start-1:stop+214]
        broken = left[part[:-1]]&right[part[1:]]
        # The last real token has no right-hand neighbor at the corpus boundary.
        bad = illegal[x[start:stop+213]]
        bad |= broken[:len(bad)]
        bad[:len(broken)-1] |= broken[1:]
        assert len(bad)==stop-start+213
        recent = np.maximum.accumulate(np.where(bad,np.arange(len(bad)),-1))
        candidate = start+np.flatnonzero(recent[213:]<np.arange(stop-start))
        total += len(candidate)
        for i in candidate:
            if all(bytes(x[i+j:i+j+8]) not in forbidden for j in (0,48,96,144)):
                selected.append(i)
    src = load(out/'source.json')
    assert cfg['source']==digest(out/'source.json') and src['sha']==digest(out/'selection.npz')
    assert total==src['original'] and src['eligible']==len(selected)
    chosen = np.random.Generator(np.random.PCG64(4871)).permutation(np.asarray(selected,dtype='i4'))[:1048576]
    eq(chosen,arrays(out/'selection.npz')['starts'],strict=True)
    h = sha256()
    for ids in np.split(chosen,64):
        h.update(x[ids[:,None]+np.arange(214)])
    assert cfg['practice']==h.hexdigest()


def inputs(root,out,cfg):
    parent = root/'exp_00484/001_edgepack'
    ref = load(parent/'verified.json')
    assert cfg['f484']==digest(parent/'verified.json') and ref==load(parent/'scores.json')
    assert ref['setup']==digest(parent/'setup.json') and ref['shortest']==4
    assert load(parent/'setup.json')['checkpoints']==cfg['checkpoints']
    corpus = root/'exp_00257/001_corpus'
    pieces = [bytes.fromhex(p) for p in load(corpus/'pieces.json')]
    freq = np.array(load(corpus/'verified.json')['splits']['train']['frequencies'])
    source = root/'exp_00469/001_bitmerge'
    assert digest(source/'selection.npz')==load(source/'source.json')['packet']
    assert digest(parent/'selection.npz')==load(parent/'source.json')['packet']
    orig = arrays(source/'selection.npz')
    panels = dict(base=orig['base'],other=orig['other'],novel=arrays(parent/'selection.npz')['novel'])
    practice(corpus,root,out,cfg,[orig['pilot'],*panels.values()],pieces)
    return panels,pieces,freq,ref


def masks(rows,pieces,freq):
    acceptable = {i for i,p in enumerate(pieces) if freq[i]<=400000 and any(
        65<=ch<=90 or 97<=ch<=122 for ch in p)}
    first,old,new = np.zeros((3,len(rows),8),dtype=bool)
    for i,r in enumerate(rows):
        partner = rows[(i+len(rows)//2)%len(rows)]
        for j,t in enumerate(r[206:]):
            first[i,j] = t in acceptable and t in r[:48] and t not in r[48:206+j] and t not in partner[:48]
            old[i,j] = t in acceptable and t in r[:96] and t not in r[96:206+j] and t not in partner[:96]
            new[i,j] = t not in r[:206+j] and t not in partner[:96]
    return dict(first=first,old=old,new=new)


def training(s,out):
    t = np.arange(1,4097)
    rates = .0005*np.where(t<=128,t/128,.55+.45*np.cos(np.pi*(t-128)/(4096-128)))
    n = 57*512+1024+513*28+29*512+513*512
    table = s['training']
    assert set(table)=={'Direct','Tree','Short','DirectBroken','DirectLatest','TreeBroken','TreeLatest'}
    for arm,r in table.items():
        assert r==load(out/(arm+'.json')) and r['setup']==s['setup']
        assert r['log']==digest(out/(arm+'.npz')) and r['weights']==digest(out/(arm+'.pt'))
        assert r['initial']!=r['final'] and r['seconds']>0
        assert set(r['pilots'])=={'1024','4096'} and min(x['saving'] for x in r['pilots'].values())>=.02
        assert r['params']==n+56*512*int(arm.startswith('Direct'))
        z = arrays(out/(arm+'.npz'))
        assert z['trace'].shape==(4096,2) and np.isfinite(z['trace']).all()
        same(z['rates'],rates)
    assert len({v['initial'] for v in table.values()})==2


def storage(out,name,rows,s,prior):
    signed,edges = {},{}
    n = len(rows)
    for key,m in s['files'].items():
        if not key.startswith(name):
            continue
        tag = key[len(name):]
        fn = out/(key+'.bin')
        assert digest(fn)==m['sha'] and fn.stat().st_size==m['size']==m['stride']*n
        data = np.fromfile(fn,dtype='u1').reshape(n,-1)
        bits = np.unpackbits(data,axis=1)
        if tag.startswith('Raw'):
            target = rows[:,206-m['positions']:206].copy()
            if tag.endswith('Swap'):
                width = 96 if tag=='RawPairSwap' else 48
                target[:,:width] = np.roll(target[:,:width],n//2,axis=0)
            eq(read14(bits,m['positions']),target)
        elif tag in ('Older','Newer') or tag.endswith('Branches'):
            assert m['stride']==28 and m['bits']==4
            edges[tag] = bits.reshape(n,2,28,4)
        else:
            assert m['stride']==28
            eq(read14(bits[:,28:],14),rows[:,192:206])
            assert m['distinct']==len(set(map(bytes,bits[:,:28])))
            signed[tag] = bits[:,:28]
    assert s['files'][name+'Newer']['sha']==prior['files'][name+'Q4Children']['sha']
    assert s['files'][name+'FrozenShort']['sha']==prior['files'][name+'Q4']['sha']
    assert len(edges)==10
    eq(edges['TreeLatestBranches'][:,0],edges['TreeLatestBranches'][:,1])
    for k in ('Frozen','Tree'):
        for suffix in ('Reverse','FirstSwap'):
            eq(edges[k+suffix+'Branches'][:,1],edges[k+'Branches'][:,1])
    for k in ('Frozen','Tree','TreeBroken','TreeLatest'):
        eq(edges[k+'Branches'][:,1,:,0],signed[k+'Short'])


def verify(x,tags,report,controls):
    n = len(x['Raw16'])//2
    for tag,mask in tags.items():
        assert controls[tag]==mask.sum()
    assert controls['old']>=200 and controls['first']>=100
    tests = [('pair','110',None),('leaf','158',None),('old','110','old'),
             ('first','158','first'),('old_swap','PairSwap','old'),('first_swap','FirstSwap','first')]
    estimates = {('raw',k):pairs(x['Raw'+r]-x['Raw206'],tags.get(mask)) for k,r,mask in tests}
    check_intervals({'raw':controls['evidence']},estimates,n,4872)
    assert verdict(controls['evidence'],[(k,.2 if mask else .005) for k,r,mask in tests])=='success'
    assert set(report['costs'])==set(x)
    for key,v in x.items():
        rec = report['costs'][key]
        same(v.mean(),rec['bits'])
        same(v[:,0].mean(),rec['immediate'])
        for label,m in tags.items():
            same(v[m].mean(),rec[label])
    effects = report['effects']
    terms = {}
    for k in ('Tree','Direct','Frozen'):
        sources = [('direct','Direct'),('full','Raw206'),('short','Short'),('own',k+'Short'),
                   ('pair',k+'PairSwap'),('first_swap',k+'FirstSwap'),('frozen','FrozenShort'),
                   ('reverse',k+'Reverse')]
        if k!='Frozen':
            sources += [('latest',k+'Latest'),('broken',k+'Broken'),('zero','Frozen')]
            terms[k,'retained'] = pairs(x['FrozenShort']-x[k+'Short'])
            terms[k,'practiced'] = pairs(x['Short']-x[k+'Short'])
        for label,ref in sources:
            diff = x[ref]-x[k]
            terms[k,('first_all' if label=='first_swap' else label)] = pairs(diff)
            for tag,mask in tags.items():
                code = label if label=='first_swap' and tag=='first' else tag+'_'+label
                terms[k,code] = pairs(diff,mask)
    assert set(terms)=={(k,j) for k,v in effects.items() for j in v}
    check_intervals(effects,terms,n,4872)
    for k in ('Tree','Direct'):
        req = [(key,.01) for key in ('short','frozen','latest','broken','pair')]
        req += [(key,.1) for key in ('old_short','old_latest','old_pair','first_swap')]
        assert verdict(effects[k],req)==report['use'][k]
    for k in ('Frozen','Tree'):
        req = [(key,.01 if key in ('own','pair') else .1)
               for key in ('own','pair','old_own','old_pair','first_swap')]
        assert verdict(effects[k],req)==report['transfer'][k]
    for k,labels,expected in [('Direct',('retained','practiced'),report['retained']['Direct']),
                              ('Tree',('retained','practiced'),report['retained']['Tree']),
                              ('Tree',('direct',),report['closeness'])]:
        outcome = verdict(effects[k],[(j,-.01) for j in labels])
        if any(effects[k][j]['mean']<=-.01 for j in labels):
            outcome = 'negative'
        assert outcome==expected


def main(out,root):
    cfg,s = load(out/'setup.json'),load(out/'verified.json')
    assert cfg['spec_sha256']==digest(Path(__file__).parents[1]/'tasks/00475-subword-edgelevel.json')
    assert s==load(out/'scores.json') and digest(out/'setup.json')==s['setup']
    panels,pieces,freq,ref = inputs(root,out,cfg)
    training(s,out)
    print('Practice order, frozen records and checkpoints passed')
    for name,rows in panels.items():
        storage(out,name,rows,s,ref)
        x = {}
        for key,sha in s['raw'].items():
            if key.startswith(name):
                f = out/(key+'.npz')
                assert digest(f)==sha
                x[key[len(name):]] = predictions(arrays(f),rows[:,206:])
        verify(x,masks(rows,pieces,freq),s['reports'][name],cfg['controls'][name])
        print(name,'packets, repeats, costs, intervals, utility and retention verified')
    reports = s['reports'].values()
    for field in ('use','transfer','retained'):
        for name,expected in s[field].items():
            assert min((r[field][name] for r in reports),key=ORDER.index)==expected
    close = min((r['closeness'] for r in reports),key=ORDER.index)
    assert s['direct']==(close if s['use']['Direct']=='success' else 'unqualified')
    assert s['decision']==s['use']['Tree']
    print('Primary',s['decision'],'direct evidence',s['use']['Direct'],'retained',s['retained'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:3]))

"""F318. Independent CPU recount of alignment fits, serialized edits and old reads."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

import audit288 as base
import audit317
from audit288 import IDX,POS,TARGET,N,close,load,digest

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00306-subword-align.json'
READERS = ('Uniform','Freeze')
SIZES = dict(Small=256,Mid=2048,Full=16384,Rotate=16384,Rigid=16384)
EDITS = ('Direct','Inverse','Unrelated')
eq = np.testing.assert_array_equal


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def bindings(out,f257,f259,f296,f317):
    result,cfg = load(out/'verified.json'),load(out/'setup.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    spec = load(SPEC)
    assert digest(SPEC)==cfg['spec_sha256'] and digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    gates = spec['input']+spec['control']+spec['measurement']
    for g,o in zip(gates,cfg['observations'],strict=True):
        assert g['group']==o['group'] and g['metric']==o['metric']
        assert g['op']=='==' and g['limit']==o['value']==0 and g['min_count']<=o['count']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for n,folder in ((257,f257),(259,f259),(296,f296),(317,f317)):
        old = load(folder/'verified.json')
        assert digest(folder/'verified.json')==cfg['f'+str(n)]
        assert old==load(folder/'scores.json') and old['setup']==digest(folder/'setup.json')
        meta = load(folder/'setup.json')
        if n==257:
            for name,h in meta['artifacts'].items():
                assert digest(folder/name)==h
            assert digest(folder/'train.bin')==old['splits']['train']['sha']
        else:
            assert meta['f257']==cfg['f257']
        if n in (259,296):
            for name in (READERS if n==296 else ('Mean',)):
                assert digest(folder/(name+'.pt'))==old['updates'][name]['weights']
    assert '3090' in cfg['device'] and cfg['device']==meta['device']
    for key in ('f259','f296'):
        assert cfg[key]==meta[key]
    for k in ('panel','F259Mean',*READERS,'Uniform-borrow','Freeze-borrow'):
        assert digest(f317/(k+'.npz'))==old['raw'][k]
    assert set(result['arms'])==set(READERS)
    assert digest(out/'anchors.npz')==cfg['anchors']
    names = {r+'-'+m+ext for r in READERS for m in SIZES for ext in ('.npz','.f32')}
    assert set(result['raw'])==names
    for name in names:
        assert digest(out/name)==result['raw'][name]
    return cfg,result,old


def anchors(out,f257,ref,test,cfg):
    data = read(out/'anchors.npz')
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    nouns = np.array(sorted(pieces.index((' '+s).encode()) for s in base.WORDS),dtype='<u2')
    eq(np.unique(ref[IDX,POS]),nouns)
    eq(np.unique(test[IDX,POS]),nouns)
    eq(data['nouns'],nouns,strict=True)
    train = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    starts = np.random.default_rng(3181).choice(len(train)-7,32768,replace=False)
    rows = train[starts[:,None]+np.arange(8)]
    # Keep the earliest occurrence in RNG order, even across different offsets.
    keep = ~np.isin(rows,nouns).any(1)
    eligible = np.flatnonzero(keep)
    _,first = np.unique(rows[eligible],axis=0,return_index=True)
    selected = eligible[np.sort(first)[:16384]]
    assert len(selected)==16384
    eq(data['starts'],starts[selected],strict=True)
    eq(data['ids'],rows[selected],strict=True)
    assert cfg['anchor_rows']==sha256(rows[selected]).hexdigest()
    assert set(map(bytes,data['ids'])).isdisjoint(map(bytes,np.vstack((ref,test))))
    assert set(data)=={'ids','nouns','starts','F259Mean',*READERS}
    for k in ('F259Mean',*READERS):
        assert data[k].shape==(16384,1024) and data[k].dtype==np.uint8
        z = data[k].view('<f2').reshape(-1,256).astype(float)
        assert np.isfinite(z).all()
        np.testing.assert_allclose(np.linalg.norm(z,axis=1),1,rtol=0,atol=.001)
    return data


def check_map(x,y,a,b,method):
    """Check stored FP32 coefficients in FP64, including the unrounded intercept."""
    n,d = x.shape
    assert x.shape==y.shape and a.shape==(d,d) and b.shape==(d,)
    assert all(z.dtype==np.float64 and np.isfinite(z).all() for z in (x,y,a,b))
    u,v = x.mean(0),y.mean(0)
    x,y = x-u,y-v
    if method=='Rotate':
        y = y[np.arange(n)-1]
    eye = np.eye(d)
    norm = np.linalg.norm
    if method=='Rigid':
        # Decompose the reverse matrix. The optimum has A' C symmetric
        # positive semidefinite, with trace equal to the sum of singular values.
        reverse = y.T@x
        right,s,left_t = np.linalg.svd(reverse,full_matrices=False)
        expected = (right@left_t).T
        normal = a.T@reverse.T
        np.testing.assert_allclose(a.T@a,eye,rtol=0,atol=3e-7)
        assert norm(normal-(right*s)@right.T)<=4e-7*max(norm(s),1.)
        np.testing.assert_allclose(np.trace(normal),s.sum(),rtol=2e-7,atol=1e-9)
    else:
        penalty = n/(100*d)
        # Dual equations for the underdetermined fit. Otherwise use
        # two triangular solves on a Cholesky factor of the normal matrix.
        if n<d:
            expected = x.T@np.linalg.solve(x@x.T+penalty*np.eye(n),y)
        else:
            lower = np.linalg.cholesky(x.T@x+penalty*eye)
            expected = np.linalg.solve(lower.T,np.linalg.solve(lower,(y.T@x).T))
        residual = x.T@(x@a-y)+penalty*a
        assert norm(residual)<=3e-7*max(1.,norm(x.T@x)*norm(a))
    np.testing.assert_allclose(a,expected,rtol=2e-7,atol=1e-7)
    np.testing.assert_allclose(b,v-u@expected,rtol=2e-7,atol=1e-7)


def solution(path,source,target,method):
    assert path.stat().st_size==1050624
    rows = np.fromfile(path,dtype='<f4').reshape(513,512).astype(float)
    a,b = rows[:-1],rows[-1]
    n = SIZES[method]
    check_map(base.vectors(source[:n],None),base.vectors(target[:n],None),a,b,method)
    return a,b


def words(ref,test,plain,readout,method,fields):
    hits = readout==test[TARGET]
    noun = readout[IDX,POS]
    unchanged = noun==test[IDX,POS]
    correct = hits[IDX,POS]
    desired = TARGET if method=='Direct' else IDX
    if method=='Unrelated':
        group = (IDX//512+2-IDX//128%2)%5
        desired = group*512+(IDX%512//256)*256+IDX%128
    for k,x in dict(exact=hits.all(1),noun=correct,source=unchanged,changed=~unchanged,
                    surround=hits.sum(1)-correct==7,direction_dest=noun==test[desired,POS]).items():
        base.groups(x,fields[k])
    close(hits.mean(0),fields['per_token'])
    close(hits[IDX,7-POS].mean(),fields['other_position'])
    close(np.isin(readout[:,0],ref[:,0]).mean(),fields['copied_name'])
    close((readout[:,1]==ref[0,1]).mean(),fields['copied_verb'])
    close((noun!=plain[IDX,POS]).mean(),fields['changed_from_read'])
    damage = (plain==test)&(readout!=test)
    damage[IDX,POS] = False
    close(damage.any(1).mean(),fields['new_damage'])


def transcript(seen,packet,ids):
    assert packet.shape==(N,1024) and packet.dtype==np.uint8
    assert ids.shape==(N,8) and ids.dtype==np.uint16 and ids.max()<10000
    for row,label in zip(packet,ids,strict=True):
        assert seen.setdefault(bytes(row),bytes(label))==bytes(label)


def check_wire(ref,test,donor,own,matrix,offset,raw,record,seen):
    assert set(raw)=={k+suffix for k in (*EDITS,'Old') for suffix in ('','_wire')}
    assert set(record['scores'])==set(EDITS)
    old = base.vectors(donor['Plain_wire'],None)
    now = base.vectors(own['Plain_wire'],None)
    # Regenerate the forty directions from sender reference packets only.
    effects = base.meaning(base.vectors(donor['source'][:N],None))
    for k in EDITS:
        shifts = effects[k]@matrix
        base.check_packet(now+shifts[IDX//64],raw[k+'_wire'],None)
        words(ref,test,own['Plain'],raw[k],k,record['scores'][k])
        if k=='Direct':
            direct = base.meaning(base.vectors(own['source'][:N],None))['Direct']
            cosine = [u@v/(np.linalg.norm(u)*np.linalg.norm(v)) for u,v in zip(shifts,direct,strict=True)]
            close(np.mean(cosine),record['alignment'])
    base.check_packet(old@matrix+offset,raw['Old_wire'],None)
    for k in (*EDITS,'Old'):
        transcript(seen,raw[k+'_wire'],raw[k])
    return base.baseline(test,raw['Old'],record['legacy'])


def decision(test,own,borrowed,rotated,raw,record,readable,weights):
    target = test[TARGET]
    change = dict(own=own['Direct'],untranslated=borrowed['Direct'],Rotate=rotated['Direct'],
                  Unrelated=raw['Unrelated'],Inverse=raw['Inverse'])
    old = dict(read_untranslated=borrowed['legacy'],read_Rotate=rotated['Old'])
    gaps = record['contrasts']
    assert set(gaps)==set(change)|set(old)
    direct = (raw['Direct']==target).all(1).astype(float)
    restored = (raw['Old']==test).all(1).astype(float)
    edit = direct.sum()>=1920
    for k,control in change.items():
        effect = direct-(control==target).all(1)
        _,lo = base.interval(effect,weights,gaps[k])
        if k=='own':
            edit &= lo>-.05
        else:
            edit &= effect.sum()>=640 and lo>0
    for k,control in old.items():
        _,lo = base.interval(restored-(control==test).all(1),weights,gaps[k])
        readable &= lo>0
    assert edit==record['edit_pass'] and readable==record['read_pass']


def audit(out,f257,f259,f296,f317):
    cfg,result,prior = bindings(out,f257,f259,f296,f317)
    ref,test = base.check_panel(f317,f257)
    data = anchors(out,f257,ref,test,cfg)
    weights = base.resample()
    cases = {}
    for name in ('F259Mean',*READERS):
        packet = cases[name] = read(f317/(name+'.npz'))
        previous = prior['arms'][name]
        base.check_packets(packet,None,False,False,previous)
        base.outcomes(ref,test,packet,weights,previous,False,False)
        assert previous['qualified'] and previous['direct_pass']
    donor = cases['F259Mean']
    for name in READERS:
        own = cases[name]
        borrowed = read(f317/(name+'-borrow.npz'))
        audit317.check_direction(ref,test,borrowed,own,donor,prior['transfer'][name],weights,True)
        seen = {}
        transcript(seen,own['source'][:N],own['reference'])
        transcript(seen,donor['Plain_wire'],borrowed['legacy'])
        for k in ('Plain',*EDITS):
            transcript(seen,own[k+'_wire'],own[k])
        for k in EDITS:
            transcript(seen,borrowed[k+'_wire'],borrowed[k])
        rotated = read(out/(name+'-Rotate.npz'))
        assert set(result['arms'][name])==set(SIZES)
        for method in SIZES:
            tag = name+'-'+method
            matrix,offset = solution(out/(tag+'.f32'),data['F259Mean'],data[name],method)
            raw = read(out/(tag+'.npz'))
            record = result['arms'][name][method]
            readable = check_wire(ref,test,donor,own,matrix,offset,raw,record,seen)
            decision(test,own,borrowed,rotated,raw,record,readable,weights)
            if method=='Rotate':
                assert not record['edit_pass'] and not record['read_pass']
        print('Checked',name,'maps, packets, changes and readbacks',flush=True)
        del seen
    success = result['arms']['Uniform']['Full']['edit_pass']
    assert result['decision']==('success' if success else 'negative')
    print('F318 independent CPU recount passed',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    audit(*map(Path,sys.argv[1:]))

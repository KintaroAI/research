"""F477. Audit wire bytes, training parity, paired intervals and gates without a GPU."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

import audit469 as earlier
from audit418 import arrays, check_intervals, digest, load, same
from audit453 import ORDER, verdict
from audit463 import pairs, read14

eq = np.testing.assert_array_equal
DESIGNS = ('Bit28','Soft28','Bit112','Soft112','Direct')
NEW = ('Soft28','Bit112','Soft112')
LABELS = [d+c for d in (*NEW,'Direct') for c in ('','Latest','Broken') if d+c!='Direct']


def inputs(out,root,cfg):
    old = root/'exp_00469/001_bitmerge'
    baseline = load(old/'verified.json')
    assert cfg['f469']==digest(old/'verified.json') and baseline==load(old/'scores.json')
    assert baseline['setup']==digest(old/'setup.json')
    assert digest(old/'source.json')==cfg['source']
    assert digest(old/'selection.npz')==load(old/'source.json')['packet']
    corpus = root/'exp_00257/001_corpus'
    values = arrays(old/'selection.npz')
    data = np.memmap(corpus/'train.bin',mode='r',dtype='<u2')
    assert values['starts'].shape==(2097152,) and values['pilot'].shape==(512,214)
    stream = sha256()
    for starts in np.split(values['starts'],64):
        stream.update(data[starts[:,None]+np.arange(118)])
    assert stream.hexdigest()==cfg['stream']==load(old/'setup.json')['stream']
    pieces = [bytes.fromhex(p) for p in load(corpus/'pieces.json')]
    freq = np.asarray(load(corpus/'verified.json')['splits']['train']['frequencies'])
    book = np.fromfile(root/'exp_00463/001_envelope/lengths.bin',dtype='u1')
    return old,baseline,values,pieces,freq,book


def trained(s,out,old):
    assert old['features']==s['features'] and set(s['training'])==set(LABELS)
    t = np.arange(1,8193)
    rates = .0005*np.where(t<=256,t/256,.55+.45*np.cos(np.pi*(t-256)/(8192-256)))
    for label,rec in s['training'].items():
        assert rec==load(out/(label+'.json')) and rec['setup']==s['setup']
        assert rec['log']==digest(out/(label+'.npz')) and rec['weights']==digest(out/(label+'.pt'))
        assert rec['initial']!=rec['final'] and rec['seconds']>0
        assert set(rec['pilots'])=={'2048','8192'} and min(m['saving'] for m in rec['pilots'].values())>=.02
        ref = 'Direct' if label.startswith('Direct') else 'Tree'
        extra = (84*513+168*512) if '112' in label else 0
        assert rec['params']==old['training'][ref]['params']+extra
        if not extra:
            assert rec['initial']==old['training'][ref]['initial']
        z = arrays(out/(label+'.npz'))
        assert np.isfinite(z['trace']).all() and z['trace'].shape==(8192,2)
        same(z['rates'],rates)
    for d in NEW:
        assert len({rec['initial'] for k,rec in s['training'].items() if k.startswith(d)})==1
    assert s['training']['Bit112']['initial']==s['training']['Soft112']['initial']


def packets(out,s,panel,rows):
    names = {l for l in LABELS if not l.startswith('Direct')}
    edge_names = {panel+k+'Children' for k in names}
    roots = {panel+k+t for k in LABELS for t in ('','Swap','Signs')
             if t!='Signs' or k.startswith('Soft')}
    assert {k for k in s['files'] if k.startswith(panel)}==edge_names|roots
    assert {k for k in s['raw'] if k.startswith(panel)}==roots
    codes = {}
    for k in roots|edge_names:
        meta = s['files'][k]
        path = out/(k+'.bin')
        assert digest(path)==meta['sha'] and path.stat().st_size==meta['size']==len(rows)*meta['stride']
        data = np.fromfile(path,dtype='u1').reshape(len(rows),-1)
        if k in roots:
            assert data.shape[1]==28
            bits = np.unpackbits(data,axis=1)
            eq(read14(bits[:,28:],14),rows[:,192:206])
            codes[k] = bits[:,:28]
            assert meta['distinct']==len(set(map(bytes,codes[k])))
        elif 'Soft' in k:
            width = 112 if '112' in k else 28
            assert data.shape[1]==width*4
            values = np.fromfile(path,dtype='>f2').astype('f4').reshape(len(rows),2,width)
            assert np.isfinite(values).all() and np.abs(values).max()<=1
            same((np.abs(values)>=.99).mean(),meta['saturation'])
        else:
            assert data.shape[1]==28 and meta['saturation']==1.
            eq(data,np.packbits(np.unpackbits(data,axis=1).reshape(len(rows),2,112).reshape(len(rows),224),axis=1))
    for k,array in codes.items():
        if k.endswith(('Swap','Signs')):
            other = codes[k.removesuffix('Swap').removesuffix('Signs')]
            same((other!=array).sum(1).mean(),s['files'][k]['changes'])
            if k.endswith('LatestSwap'):
                eq(other,array)


def verify(cost,tags,summary,controls):
    old,new = tags['old'],tags['new']
    n = len(old)//2
    assert old.sum()==controls['old']>=200 and new.sum()==controls['new']
    diff = cost['Raw62']-cost['Raw110']
    raw = {('r','full'):pairs(diff),('r','old'):pairs(diff,old),
           ('r','swap'):pairs(cost['RawSwap2']-cost['Raw110'],old)}
    check_intervals({'r':controls['stats']},raw,n,4693)
    assert verdict(controls['stats'],[('full',.02),('old',.2),('swap',.2)])=='success'
    assert set(summary['summary'])==set(cost)
    for k,v in cost.items():
        item = summary['summary'][k]
        same(v.mean(),item['bits'])
        same(v[:,0].mean(),item['first'])
        same(v[new].mean(),item['new'])
        same(v[old].mean(),item['old'])
    measures = {}
    for k in DESIGNS:
        refs = [('latest',k+'Latest'),('broken',k+'Broken'),('displaced',k+'Swap'),('bit28','Bit28'),
                ('original','Original'),('raw','Raw16'),('direct','Direct'),('huffman','Huffman')]
        if k.startswith('Soft'):
            refs.append(('signs',k+'Signs'))
        for label,ref in refs:
            measures[k,label] = pairs(cost[ref]-cost[k])
        measures[k,'old_latest'] = pairs(cost[k+'Latest']-cost[k],old)
        measures[k,'new_latest'] = pairs(cost[k+'Latest']-cost[k],new)
        measures[k,'old_swap'] = pairs(cost[k+'Swap']-cost[k],old)
        for c in ('Latest','Broken'):
            measures[k,c+'Huffman'] = pairs(cost['Huffman']-cost[k+c])
    for label,b,a in [('soft','Soft112','Soft28'),('binary','Bit112','Bit28'),
                      ('wide','Soft112','Bit112'),('narrow','Soft28','Bit28')]:
        measures[label,'cost'] = pairs(cost[a]-cost[b])
        for c in ('Latest','Broken'):
            measures[label,c] = pairs((cost[b+c]-cost[b])-(cost[a+c]-cost[a]))
    stats = summary['effects']
    assert set(measures)=={(k,j) for k,r in stats.items() for j in r}
    check_intervals(stats,measures,n,4694)
    gates = [('raw',.02),('latest',.01),('broken',.01),('original',.01),
             ('displaced',.01),('old_latest',.10),('old_swap',.10)]
    utility = {k:verdict(stats[k],gates) for k in DESIGNS}
    assert summary['utility']==utility
    for k in NEW:
        combined = verdict(stats[k],gates+[('bit28',.01),('direct',-.01)])
        if stats[k]['direct']['mean']<=-.01:
            combined = 'negative'
        assert summary['approach'][k]==min(combined,utility['Direct'],key=ORDER.index)


def main(out,root):
    cfg = load(out/'setup.json')
    s = load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    path,old,z,pieces,freq,book = inputs(out,root,cfg)
    trained(s,out,old)
    print('Verified F469 fingerprints, input order, training logs and controls')
    for panel in ('base','other'):
        rows = z[panel]
        tags = earlier.masks(rows,pieces,freq)['2']
        earlier.packets(path,old,panel,rows,book)
        packets(out,s,panel,rows)
        wanted = {'Bit28':'Tree2','Bit28Latest':'Latest2','Bit28Broken':'Broken2','Direct':'Direct2'}
        wanted.update({k+'Swap':v+'Swap' for k,v in list(wanted.items())})
        wanted.update({k:k for k in ('Original','Raw16','Raw62','Raw110','RawSwap2','Huffman')})
        assert cfg['replayed']['keys']==wanted
        cost = {}
        for record in (old,s):
            for name,sha in record['raw'].items():
                if name.startswith(panel):
                    label = name[len(panel):]
                    if record is old:
                        if label not in wanted.values():
                            continue
                        label, = [k for k,r in wanted.items() if r==label]
                    fn = (path if record is old else out)/(name+'.npz')
                    assert digest(fn)==sha and label not in cost
                    cost[label] = earlier.predictions(arrays(fn),rows[:,206:])
        verify(cost,tags,s['reports'][panel],cfg['controls'][panel])
        print(panel,'child bytes, roots, costs, intervals, controls and decisions verified')
    for key in ('utility','approach'):
        for k,result in s[key].items():
            assert result==min((d[key][k] for d in s['reports'].values()),key=ORDER.index)
    assert s['decision']==s['approach']['Bit112']
    print('Primary',s['decision'],'comparison',s['approach'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:3]))

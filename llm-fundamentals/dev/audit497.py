"""F497. Verify case order, serialized values, reused slots and all decisions on CPU."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from audit418 import arrays,check_intervals,digest,load,same
from audit453 import verdict,ORDER
from audit463 import pairs,read14
from audit469 import predictions
from recall_panel import BLANK
from story_corpus import BASE
from subword_recheck import corpus_matches

eq = np.testing.assert_array_equal
SHAPES = ('DoubleB','DoubleC','DoubleD','Right','Left')
MODELS = ('QuarterTree','RepeatTree')


def sample(out,root,metadata,panels,corpus,pieces,freq):
    name = 'data39.json'
    assert list(metadata['sources'])==[name]
    raw = (BASE/name).read_bytes()
    assert sha256(raw).hexdigest()==metadata['sources'][name]==(
        'd1f3af9a536232e752c772b5d9ad7b9218afafc3115727853f47f55f92828187')
    stories = [v['story'].strip() for v in json.loads(raw)]
    assert len(stories)==100000
    old = arrays(root/'exp_00469/001_bitmerge/selection.npz')
    prior = np.vstack([*panels.values(),old['pilot']])
    assert prior.shape==(25088,214)
    avoid = set(map(bytes,prior[:,:192].reshape(-1,48)))|set(map(bytes,prior[:,-24:]))
    vocabulary = Tokenizer.from_file(str(corpus/'tokenizer.json'))
    counts = Counter()
    seen,accepted = set(),set()
    cases,locations = [],[]
    rng = np.random.default_rng(4971)
    for start in range(0,len(stories),256):
        batch = stories[start:start+256]
        encodings = vocabulary.encode_batch(batch,add_special_tokens=False)
        for i,item in enumerate(encodings):
            canonical = ' '.join(batch[i].casefold().split())
            if canonical in seen:
                counts['duplicate'] += 1
                continue
            seen.add(canonical)
            ids = item.ids
            if len(ids)<=215:
                counts['short'] += 1
                continue
            where = int(rng.integers(len(ids)-215))+1
            row = np.array(ids[where:where+214],dtype='<u2')
            if BLANK.search(b''.join(map(pieces.__getitem__,row))):
                counts['blank'] += 1
                continue
            prefix,end = bytes(row[:192]),bytes(row[190:])
            if end in avoid or any(bytes(row[j:j+48]) in avoid for j in range(0,192,48)):
                counts['prior'] += 1
                continue
            if end in accepted or prefix in accepted:
                counts['repeat'] += 1
                continue
            accepted.update((prefix,end))
            cases.append(row)
            locations.append((start+i,where))
    counts['eligible'] = len(cases)
    assert dict(counts)==metadata['counts']
    picks = rng.permutation(len(cases))[:9216]
    selected = arrays(out/'selection.npz')
    eq(np.asarray(locations)[picks],selected['reserve'])
    subset = np.stack(cases)[picks]
    window = subset[:,:192].reshape(-1,48).copy()
    train = np.memmap(corpus/'train.bin',mode='r',dtype='<u2')
    found = corpus_matches(train,dict(parts=window,end=subset[:,190:].copy()),freq)
    hits = np.column_stack((found['parts'].reshape(-1,4),found['end']))
    eq(hits,selected['hits'])
    eq(subset[~hits.any(1)][:8192],selected['fresh'])
    return selected['fresh']


def tags(rows,pieces,freq):
    active = {i for i,p in enumerate(pieces) if freq[i]<=400000 and
              any(65<=v<=90 or 97<=v<=122 for v in p)}
    labels = ['earlier','middle','latest']
    flags = {k:np.zeros((len(rows),8),bool) for k in labels+['new']}
    for i,r in enumerate(rows):
        own = [set(r[j:j+48]) for j in range(48,192,48)]
        donor = rows[(i+len(rows)//2)%len(rows)]
        skip = set(r[192:206])
        for j,t in enumerate(r[206:]):
            if t in skip:
                continue
            skip.add(t)
            found = [a for a,v in enumerate(own) if t in v]
            if len(found)==1 and t in active:
                k = found[0]
                flags[labels[k]][i,j] = t not in donor[48+48*k:96+48*k]
            elif len(found)==0:
                flags['new'][i,j] = t not in donor[48:96]
    return flags


def q4(data):
    bits = np.unpackbits(data,axis=1).reshape(len(data),28,4).astype('f4')
    level = bits[:,:,1:] @ np.array([4,2,1])
    return ((bits[:,:,0]*2-1)*(level+.5)/8).astype('f2')


def storage(root,out,name,rows,s):
    payload = {}
    n = len(rows)
    for k,m in s['files'].items():
        if not k.startswith(name):
            continue
        f = out/(k+'.bin')
        assert digest(f)==m['sha'] and f.stat().st_size==n*m['stride']==m['size']
        payload[k[len(name):]] = np.fromfile(f,dtype='u1').reshape(n,m['stride'])
    costs,signs = {},{}
    for k,h in s['raw'].items():
        if not k.startswith(name):
            continue
        f = out/(k+'.npz')
        assert digest(f)==h
        key = k[len(name):]
        costs[key] = predictions(arrays(f),rows[:,206:])
        bits = np.unpackbits(payload[key],axis=1)
        if key.startswith('Raw'):
            size = 110 if key=='Raw110' else 158
            text = rows[:,206-size:206].copy()
            if key=='RawBSwap':
                text[:,:48] = np.roll(text[:,:48],n//2,axis=0)
            eq(read14(bits,size),text)
        else:
            assert bits.shape==(n,224)
            signs[key] = bits[:,:28]
            eq(read14(bits[:,28:],14),rows[:,192:206])
            assert s['files'][k]['distinct']==len(set(map(bytes,signs[key])))
    if name!='fresh':
        path = root/'exp_00487/001_edgelevel'
        early = np.fromfile(path/(name+'Older.bin'),'u1').reshape(n,28)
        rest = np.fromfile(path/(name+'Newer.bin'),'u1').reshape(n,28)
        eq(np.column_stack([payload['Leaf'+k] for k in 'BCD']),np.column_stack((early[:,14:],rest)))
    b,c,d = [q4(payload['Leaf'+k]) for k in 'BCD']
    for layer in MODELS:
        eq(signs[layer+'Short'],q4(payload[layer+'CD'])>0)
        for swap,first in [('',b),('Swap',np.roll(b,n//2,axis=0))]:
            doubled = dict(DoubleB=(first,first,c,d),DoubleC=(first,c,c,d),DoubleD=(first,c,d,d))
            for kind,slots in doubled.items():
                key = layer+kind+swap
                assert sha256(np.stack(slots,axis=1)).hexdigest()==s['routes'][name+key]
                eq(payload[key+'Newer'],payload[layer+kind+'Newer'])
                if kind!='DoubleB':
                    eq(payload[key+'Older'],payload[layer+'BC'+swap])
                if kind!='DoubleD':
                    eq(payload[key+'Newer'],payload[layer+'CD'])
        eq(payload[layer+'DoubleBSwapOlder'],np.roll(payload[layer+'DoubleBOlder'],n//2,axis=0))
    assert len(costs)==26 and len(signs)==23 and len(payload)==59
    return costs


def verify(values,masks,control,report):
    phase = masks['earlier']
    delta = values['Raw110']-values['Raw158']
    checks = {('r','broad'):pairs(delta),('r','repeat'):pairs(delta,phase),
              ('r','swapped'):pairs(values['RawBSwap']-values['Raw158'],phase)}
    assert phase.sum()==control['earlier']
    check_intervals({'r':control['effects']},checks,4096,4872)
    assert verdict(control['effects'],[('repeat',.2),('swapped',.2),('broad',.005)])=='success'
    assert set(values)==set(report['costs'])
    for k,v in values.items():
        stored = report['costs'][k]
        same(stored['bits'],v.mean())
        same(stored['initial'],v[:,0].mean())
        for part,which in masks.items():
            same(stored[part],v[which].mean())
    prices = {}
    for tree in MODELS:
        for side in SHAPES:
            k = tree+side
            controls = [('own',tree+'Short'),('swap',k+'Swap'),('short','Short')]
            if side=='DoubleB':
                controls += [(part,tree+part) for part in SHAPES[1:]]
            for who,base in controls:
                diff = values[base]-values[k]
                prices[k,who] = pairs(diff)
                for part,which in masks.items():
                    prices[k,part+'_'+who] = pairs(diff,which)
            criteria = [(prefix+c,t) for c in ('own','short','swap')
                        for prefix,t in (('',.005),('earlier_',.1))]
            assert verdict(report['effects'][k],criteria)==report['tests'][k]
    effects = report['effects']
    assert set(prices)=={(k,j) for k,v in effects.items() for j in v}
    check_intervals(effects,prices,4096,4872)


def main(out,root):
    cfg,s = load(out/'setup.json'),load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert cfg['source']==digest(out/'source.json')
    metadata = load(out/'source.json')
    assert metadata['packet']==digest(out/'selection.npz')
    assert digest(Path(__file__).parents[1]/'tasks/00485-subword-edgefill.json')==cfg['spec_sha256']
    for label in (*MODELS,'Short'):
        path = root/('exp_00487/001_edgelevel' if label=='Short' else 'exp_00491/001_edgemix')
        key = 'f487' if label=='Short' else 'f491'
        assert cfg[key]==digest(path/'verified.json')
        info = load(path/'verified.json')['training'][label]
        assert info['weights']==digest(path/(label+'.pt')) and info['final']==cfg['actors'][label]
    corpus = root/'exp_00257/001_corpus'
    freq = np.asarray(load(corpus/'verified.json')['splits']['train']['frequencies'])
    pieces = [bytes.fromhex(x) for x in load(corpus/'pieces.json')]
    source = arrays(root/'exp_00469/001_bitmerge/selection.npz')
    panels = dict(base=source['base'],other=source['other'],
                  novel=arrays(root/'exp_00484/001_edgepack/selection.npz')['novel'])
    panels['fresh'] = sample(out,root,metadata,panels,corpus,pieces,freq)
    print('Open shard 39 sampled exactly. Training hits and ordering verified.')
    for name,rows in panels.items():
        masks = tags(rows,pieces,freq)
        assert cfg['counts'][name]=={k:int(v.sum()) for k,v in masks.items()}
        assert min(cfg['counts'][name].values())>=100
        prices = storage(root,out,name,rows,s)
        verify(prices,masks,cfg['controls'][name],s['reports'][name])
        print(name,'costs, wires, masks and intervals verified')
    reports = list(s['reports'].values())
    for label in MODELS:
        for side in SHAPES:
            k = label+side
            assert s['tests'][k]==min((r['tests'][k] for r in reports),key=ORDER.index)
    main_key = 'QuarterTreeDoubleB'
    assert s['decision']==s['tests'][main_key]
    def lower(mark):
        return all(r['effects'][main_key][mark]['ci95'][0]>0 for r in reports)
    resolved = s['decision']=='success' and lower('Left') and lower('earlier_Right')
    assert s['resolved']==resolved and s['better_overall']==(resolved and lower('Right'))
    assert s['better_earlier']==(resolved and lower('earlier_Left'))
    print('Primary',s['decision'],'resolution',resolved,'all shapes',s['tests'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))

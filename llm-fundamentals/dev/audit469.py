"""F469. Independent exposure, packet and paired decision accounting on CPU."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from audit418 import arrays, check_intervals, digest, load, same
from audit453 import verdict, ORDER
from audit463 import pairs, read14, verify_huffman
from recall_panel import BLANK
from subword_recheck import corpus_matches
import suffix_panel as old

eq = np.testing.assert_array_equal
TREES = ('Latest','Tree','Fixed','Broken')
METHODS = (*TREES,'Direct')


def exposure(train,start,pieces,held,panels):
    held = set(held)
    bad = np.array([i in held or bytes([10,10]) in p for i,p in enumerate(pieces)])
    left = np.array([p.endswith(bytes([10])) for p in pieces])
    right = np.array([p.startswith(bytes([10])) for p in pieces])
    rejected = {bytes(v[:8]) for seq in panels for v in seq[:,:192].reshape(-1,48)}
    # Scan candidates in segments. Use the most recent invalid position at each window end.
    permitted = []
    for begin in range(212000000,len(train)-117,1<<23):
        stop = min(begin+(1<<23),len(train)-117)
        x = train[begin-1:stop+118]
        blank = left[x[:-1]]&right[x[1:]]
        banned = bad[x[1:-1]]|blank[1:]|blank[:-1]
        prev = np.maximum.accumulate(np.where(banned,np.arange(len(banned)),-1))
        offsets = np.arange(0,stop-begin,4,dtype='i4')
        good = begin+offsets[prev[offsets+117]<offsets]
        for i in good:
            if bytes(train[i:i+8]) not in rejected and bytes(train[i+48:i+56]) not in rejected:
                permitted.append(i)
    valid = np.array(permitted,dtype='i4')
    use = np.random.Generator(np.random.PCG64(4691)).permutation(valid)[:2097152]
    eq(use,start,strict=True)
    return len(valid)


def inputs(root,cache,out,cfg):
    q = root/'exp_00257/001_corpus'
    train = np.memmap(q/'train.bin',mode='r',dtype='<u2')
    freq = np.asarray(load(q/'verified.json')['splits']['train']['frequencies'])
    pieces = [bytes.fromhex(z) for z in load(q/'pieces.json')]
    src = load(out/'source.json')
    assert digest(out/'source.json')==cfg['source'] and digest(out/'selection.npz')==src['packet']
    assert digest(cache/'manifest.json')==src['cache']
    z = arrays(out/'selection.npz')
    a = arrays(root/'exp_00348/001_gap/panel.npz')
    original = a['windows'][a['arrival'].ravel(),-214:]
    eq(original,np.vstack([z['pilot'],z['base']]))
    source = src['sources']
    assert set(source)==set(load(cache/'manifest.json')['shards'])|{'data42.json','data43.json','data44.json'}
    stories = old.read(('data44.json',source['data44.json']))
    docs = {old.canonical(stories[i]) for i,_ in z['reserve']}
    assert len(docs)==9216
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seen in pool.map(old.canonicalized,[(k,h) for k,h in source.items() if k!='data44.json']):
            assert docs.isdisjoint(seen)
    samples = []
    vocab = Tokenizer.from_file(str(q/'tokenizer.json'))
    for i,at in z['reserve']:
        line = vocab.encode(stories[i],add_special_tokens=False).ids
        assert 0<at<len(line)-214
        row = line[at:at+214]
        assert not BLANK.search(b''.join(pieces[k] for k in row))
        samples.append(row)
    fresh = np.array(samples,dtype='<u2')
    assert len(set(map(bytes,fresh[:,:192])))==len(set(map(bytes,fresh[:,-24:])))==9216
    records = np.vstack([original,fresh])
    requests = dict(leaves=records[:,:192].reshape(-1,48).copy(),end=records[:,-24:].copy())
    h = corpus_matches(train,requests,freq)
    hits = np.column_stack([h['leaves'].reshape(-1,4),h['end']])
    eq(hits,z['hits'])
    eq(fresh[~hits[len(original):].any(1)][:8192],z['other'])
    held = arrays(root/'exp_00440/001_courier/inputs.npz')['held']
    assert src['eligible']==exposure(train,z['starts'],pieces,held,(original,z['other']))
    stream = sha256()
    for starts in np.split(z['starts'],64):
        stream.update(train[starts[:,None]+np.arange(118)])
    assert stream.hexdigest()==cfg['stream']
    return {k:z[k] for k in ('base','other')},pieces,freq


def masks(rows,pieces,freq):
    allowed = {k for k,p in enumerate(pieces) if freq[k]<=400000 and
               any(65<=i<=90 or 97<=i<=122 for i in p)}
    out = {}
    for key,count in [('2',48),('4',96)]:
        early,new = np.zeros((2,len(rows),8),dtype=bool)
        for i,r in enumerate(rows):
            oldest = set(r[192-2*count:192-count])
            donor = rows[(i+len(rows)//2)%len(rows)]
            ignored = set(r[192-count:206])|set(donor[192-2*count:192-count])
            for j,t in enumerate(r[206:]):
                early[i,j] = t in allowed and t in oldest and t not in ignored
                new[i,j] = t not in ignored|oldest
                ignored.add(t)
        out[key] = dict(old=early,new=new)
    return out


def training(s,out,root):
    old = load(root/'exp_00463/001_envelope/verified.json')['training']['JointBit']
    leaf = old['writer']+old['reader']
    fresh = leaf+(57*512+1024+513*28)
    t = np.arange(1,8193)
    rates = .0005*np.where(t<=256,t/256,.55+.45*np.cos(np.pi*(t-256)/(8192-256)))
    for k in METHODS:
        record = s['training'][k]
        assert record==load(out/(k+'.json')) and record['setup']==s['setup']
        assert record['log']==digest(out/(k+'.npz')) and record['weights']==digest(out/(k+'.pt'))
        assert record['initial']!=record['final'] and record['seconds']>0
        assert set(record['pilots'])=={'2048','8192'}
        assert min(p['saving'] for p in record['pilots'].values())>=.02
        expected = leaf+1536*512 if k=='Direct' else fresh
        assert record['params']==expected and record['learned']==expected-(old['writer'] if k=='Fixed' else 0)
        log = arrays(out/(k+'.npz'))
        assert np.isfinite(log['trace']).all() and log['trace'].shape==(8192,2)
        same(log['rates'],rates)
    assert len({s['training'][k]['initial'] for k in TREES})==1


def packets(out,s,panel,rows,book):
    n = len(rows)
    source = rows[:,:206]
    codes = {}
    for key,meta in s['files'].items():
        if not key.startswith(panel):
            continue
        label = key[len(panel):]
        path = out/(key+'.bin')
        assert digest(path)==meta['sha'] and path.stat().st_size==n*meta['stride']==meta['size']
        data = np.fromfile(path,dtype='u1').reshape(n,-1)
        bits = np.unpackbits(data,axis=1)
        if label=='Huffman':
            same(verify_huffman(bits,source[:,-62:],book),meta['positions'])
        elif label.startswith('Raw'):
            expected = source[:,-meta['positions']:].copy()
            if 'Swap' in label:
                width = 48 if label.endswith('2') else 96
                expected[:,:width] = np.concatenate(np.split(expected[:,:width],2)[::-1])
            eq(read14(bits,expected.shape[1]),expected)
        elif label.endswith(('Leaves','Branches')):
            count = 4 if label.endswith('Leaves') else 2
            assert bits.shape[1]==count*28
            codes[label] = bits.reshape(n,count,28)
        else:
            assert bits.shape[1]==224
            eq(read14(bits[:,28:],14),rows[:,192:206])
            codes[label] = bits[:,:28]
            assert meta['distinct']==len(set(map(bytes,bits[:,:28])))
    for k in TREES:
        eq(codes[k+'1'],codes[k+'Leaves'][:,-1])
        eq(codes[k+'2'],codes[k+'Branches'][:,1])
    for k in ('Latest2','Latest4'):
        eq(codes[k],codes[k+'Swap'])
    for k,value in s['changed'][panel].items():
        if k.endswith(('Swap','Reverse')):
            baseline = k.removesuffix('Swap').removesuffix('Reverse')
        else:
            baseline = k[:-1]+('1' if k.endswith('2') else '2')
        same((codes[k]!=codes[baseline]).sum(1).mean(),value)


def predictions(record,truth):
    sample = record['direct_sample'].astype('f8')
    eq(record['direct_pred'][:2],sample.argmax(2))
    eq(record['direct_chosen'][:2],np.take_along_axis(sample,truth[:2,:,None],axis=2).squeeze(2))
    same(record['direct_total'][:2],np.logaddexp.reduce(sample,axis=2))
    result = (record['direct_total']-record['direct_chosen'])*np.log2(np.e)
    assert result.shape==(8192,8) and np.isfinite(result).all() and result.min()>=0
    return result


def verify(cost,tags,report,controls):
    n = len(cost['Raw16'])//2
    assert set(cost)==set(report['summary'])
    for k,price in cost.items():
        rec = report['summary'][k]
        same(price.mean(),rec['bits'])
        same(price[:,0].mean(),rec['first'])
        for d,labels in tags.items():
            same(price[labels['old']].mean(),rec['old'+d])
            same(price[labels['new']].mean(),rec['new'+d])
    contrasts = {}
    for d,short,long,margin in [('2','Raw62','Raw110',.02),('4','Raw110','Raw206',.005)]:
        old,new = tags[d]['old'],tags[d]['new']
        assert old.sum()==controls[d]['old']>=200 and new.sum()==controls[d]['new']
        raw = {('q','full'):pairs(cost[short]-cost[long]),('q','old'):pairs(cost[short]-cost[long],old),
               ('q','swap'):pairs(cost['RawSwap'+d]-cost[long],old)}
        evidence = controls[d]['stats']
        check_intervals({'q':evidence},raw,n,4693)
        assert verdict(evidence,[('full',margin),('old',.20),('swap',.20)])=='success'
        for kind in (METHODS if d=='2' else TREES):
            label = kind+d
            v = cost[label]
            prev = ('Latest' if d=='2' else kind)+'2'
            refs = [('original','Original'),('latest','Latest2'),('broken','Broken2'),('raw','Raw16'),
                    ('direct','Direct2'),('huffman','Huffman'),('previous',prev),('displaced',label+'Swap')]
            if kind!='Direct':
                refs.append(('reverse',label+'Reverse'))
            for key,other in refs:
                contrasts[label,key] = pairs(cost[other]-v)
            contrasts[label,'old_previous'] = pairs(cost[prev]-v,old)
            contrasts[label,'old_latest'] = pairs(cost['Latest2']-v,old)
            contrasts[label,'old_swap'] = pairs(cost[label+'Swap']-v,old)
            contrasts[label,'new'] = pairs(cost[prev]-v,new)
            if kind!='Direct' and d=='2':
                contrasts[label,'single'] = pairs(cost['Original']-cost[kind+'1'])
    check_intervals(report['effects'],contrasts,n,4694)
    req = [('raw',.02),('latest',.01),('broken',.01),('original',.01),
           ('displaced',.01),('old_latest',.1),('old_swap',.1)]
    four = [('previous',.01),('displaced',.01),('old_previous',.10),('old_swap',.10)]
    for k in ('Tree','Fixed','Direct'):
        assert verdict(report['effects'][k+'2'],req)==report['two'][k]
    for k in TREES:
        assert verdict(report['effects'][k+'4'],four)==report['four'][k]
    assert verdict(report['effects']['Tree2'],[('direct',-.02)])==report['direct']


def main(out,root,cache):
    cfg,s = load(out/'setup.json'),load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    assert cfg['f463']==digest(root/'exp_00463/001_envelope/verified.json')
    assert cfg['f466']==digest(root/'exp_00466/001_keypairs/verified.json')
    book = np.fromfile(root/'exp_00463/001_envelope/lengths.bin',dtype='u1')
    panels,pieces,freq = inputs(root,cache,out,cfg)
    training(s,out,root)
    print('Open stories, exclusions, paired training and checkpoints verified')
    for name,rows in panels.items():
        packets(out,s,name,rows,book)
        cost = {}
        for key,h in s['raw'].items():
            if key.startswith(name):
                path = out/(key+'.npz')
                assert digest(path)==h
                cost[key[len(name):]] = predictions(arrays(path),rows[:,206:])
        assert len(cost)==39
        verify(cost,masks(rows,pieces,freq),s['reports'][name],cfg['controls'][name])
        print(name,'edge bytes, roots, estimates and decisions verified')
    for d in ('two','four'):
        for k,outcome in s[d].items():
            assert outcome==min((r[d][k] for r in s['reports'].values()),key=ORDER.index)
    assert s['direct']==min((r['direct'] for r in s['reports'].values()),key=ORDER.index)
    assert s['decision']==s['two']['Tree']
    print('Primary',s['decision'],'transfer',s['four']['Tree'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))

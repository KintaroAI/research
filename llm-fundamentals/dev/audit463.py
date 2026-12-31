"""F463. Independent CPU parser, eligibility, savings and cost accounting."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit418 import arrays, check_intervals, digest, load, same
from audit440 import predictions
from audit453 import verdict, ORDER

eq = np.testing.assert_array_equal
HARD = ('JointBit','MeanBit','Random')
MESSAGE = (*HARD,'Soft')
TRAINED = (*MESSAGE,'Rare','Tail')
DIRECT = ('Raw14','Raw16','Raw62','RawSwap','RareLiteral','Rare','Tail')
METHODS = (*MESSAGE,*DIRECT,'Huffman')
WIDTH = {k:dict(Soft=81,Raw14=25,Raw62=109,RawSwap=109).get(k,28) for k in METHODS}


def recount(root,orig,panels,v,cfg):
    corpus = root/'exp_00257/001_corpus'
    parts = [bytes.fromhex(x) for x in load(corpus/'pieces.json')]
    held = set(orig['held'])
    assert len(held)==476
    forbidden = np.array([b'\n\n' in z or i in held for i,z in enumerate(parts)])
    end = np.array([p.endswith(b'\n') for p in parts])
    start = np.array([p.startswith(b'\n') for p in parts])
    protected = {bytes(x[:8]) for rows in (*panels.values(),v['pilot'])
                 for x in rows[:,:48].reshape(-1,16)}
    train = np.memmap(corpus/'train.bin',mode='r',dtype='<u2')
    allowed = []
    for block in np.split(orig['listener'],64):
        starts = block[block>=212000048]-48
        seq = train[starts[:,None]+np.arange(-1,73)]
        banned = forbidden[seq[:,1:73]].any(1)|(end[seq[:,:-1]]&start[seq[:,1:]]).any(1)
        for i,row in zip(starts[~banned],seq[~banned],strict=True):
            if not any(bytes(row[j:j+8]) in protected for j in (3,19,35)):
                allowed.append(i)
    assert len(allowed)==1794495
    eligible = np.random.Generator(np.random.PCG64(4631)).permutation(allowed)
    sample = eligible[:6144*256]
    eq(sample,v['starts'])
    x = train[sample[:,None]+np.arange(2,72)]
    assert sha256(x).hexdigest()==cfg['training']
    return sha256(x[:,48:].astype('i8')).hexdigest()


def classes(rows,p):
    letters = [any(65<=i<=90 or 97<=i<=122 for i in bytes.fromhex(word)) for word in load(p/'pieces.json')]
    counts = load(p/'verified.json')['splits']['train']['frequencies']
    early,new = np.zeros((2,len(rows),8),bool)
    for i,row in enumerate(rows):
        excluded = set(rows[(i+len(rows)//2)%len(rows),:48])
        left,right = set(row[:32]),set(row[32:62])
        for j,t in enumerate(row[62:70]):
            new[i,j] = t not in left|right|excluded
            early[i,j] = letters[t] and counts[t]<=400000 and t in left and t not in right|excluded
            excluded.add(t)
    return early,new


def pairs(x,mask=None):
    if mask is None:
        mask = np.ones_like(x,bool)
    def group(a):
        v = a.sum(1)
        return v[:len(v)//2]+v[len(v)//2:]
    return group(np.where(mask,x,0.)),group(mask)


def verify_report(cost,report,raw,early,new):
    x = {k:v[:,:8] for k,v in cost.items()}
    assert set(report['summary'])==set(cost)
    for k,v in x.items():
        r = report['summary'][k]
        same(v.mean(),r['bits'])
        same(v[early].mean(),r['early'])
        same(v[new].mean(),r['new'])
        same(v[:,0].mean(),r['first'])
        same(cost[k][:,8:].mean(),r['delayed'])
    count = len(early)//2
    baseline = dict(Raw16=pairs(x['Raw16']-x['Raw62']),TailGap=pairs(x['Raw14']-x['Raw16']),
                    Early=pairs(x['Raw16']-x['Raw62'],early),
                    EarlySwap=pairs(x['RawSwap']-x['Raw62'],early))
    check_intervals(dict(test=raw),{('test',k):v for k,v in baseline.items()},count,4632)
    assert verdict(raw,[('Raw16',.10),('TailGap',0.),('Early',.20),('EarlySwap',.20)])=='success'
    history = ('Raw14','Raw16','Tail','Rare','RareLiteral')
    required = [(k,.02) for k in (*history,'displace')]+[('early',.2),('early_swap',.2)]
    checks = {}
    for k in MESSAGE:
        for other in (*history,'Raw62','Random','Soft','Huffman','MeanBit'):
            checks[k,other] = pairs(x[other]-x[k])
        checks[k,'early'] = pairs(x['Raw16']-x[k],early)
        checks[k,'early_swap'] = pairs(x[k+'Swap']-x[k],early)
        checks[k,'displace'] = pairs(x[k+'Swap']-x[k])
        checks[k,'new'] = pairs(x['Raw16']-x[k],new)
        checks[k,'delayed'] = pairs((cost['Raw16']-cost[k])[:,8:])
        assert report['compared'][k]==verdict(report['effects'][k],required)
    check_intervals(report['effects'],checks,count,4633)
    assert report['learned']==verdict(report['effects']['JointBit'],[('MeanBit',.02),('Random',.02)])


def read14(bits,n):
    assert not bits[:,14*n:].any()
    return bits[:,:14*n].reshape(len(bits),n,14)@(2**np.arange(13,-1,-1))


def verify_huffman(bits,source,book):
    # Build canonical bit strings and check every counted suffix against original IDs.
    key = {}
    code = 0
    width = 0
    for n,t in sorted((int(w),i) for i,w in enumerate(book)):
        code <<= n-width
        width = n
        key[t] = format(code,'0%db'%n)
        code += 1
    assert code==1<<width
    sizes = bits[:,:6]@(2**np.arange(5,-1,-1))
    for size,line,orig in zip(sizes,bits,source,strict=True):
        assert 0<size<=62
        stream = ''.join(key[i] for i in orig[-size:])
        assert len(stream)<=218 and (size==62 or len(stream)+int(book[orig[-size-1]])>218)
        eq(line[6:],np.frombuffer(stream.ljust(218,'0').encode(),dtype='u1')-48)
    return sizes.mean()


def keywords(x,freq):
    out = []
    for row in x:
        last = {v:i for i,v in enumerate(row)}
        ranked = sorted(last,key=lambda k:(freq[k],-last[k]))
        chosen = sorted(ranked[:2],key=last.get) if len(ranked)>1 else list(row[-2:])
        out.append(chosen)
    return np.asarray(out)


def contents(path,s,name,history,book,freq):
    codes = {}
    rare = keywords(history[:,:48],freq)
    n = len(history)
    for label in (*METHODS,*(k+'Swap' for k in MESSAGE)):
        kind = label[:-4] if label not in METHODS else label
        meta = s['records'][name+label]
        data = path/(name+label+'.bin')
        assert meta['sha']==digest(data) and meta['kind']==kind
        w = WIDTH[kind]
        assert meta['stride']==w and data.stat().st_size==meta['size']==n*w
        stream = np.fromfile(data,dtype='u1').reshape(n,w)
        bits = np.unpackbits(stream,axis=1)
        if kind=='Huffman':
            same(verify_huffman(bits,history,book),meta['positions'])
        elif kind in MESSAGE:
            width = 28 if kind in HARD else 448
            code = bits[:,:width]
            eq(history[:,-14:],read14(bits[:,width:],14))
            if kind in HARD:
                dist = meta['traffic']
                ones = code.sum(0)
                same(ones/n,dist['frequency'])
                assert ((ones==0)|(ones==n)).sum()==dist['constant']
                assert len({row.tobytes() for row in code})==dist['distinct']
                changes = (code[:n//2]!=code[n//2:]).sum(1)
                same(changes.mean(),dist['mean_change'])
                assert 2*(changes==0).sum()==dist['same']
            else:
                a = stream[:,:56].copy().view('>f2')
                assert np.isfinite(a).all() and np.abs(a).max()<=1
            if kind==label:
                codes[kind] = code
            else:
                eq(np.concatenate(np.split(codes[kind],2)[::-1]),code)
        elif kind.startswith('Rare'):
            eq(read14(bits,16),np.c_[rare,history[:,-14:]])
        elif kind=='RawSwap':
            donor = np.concatenate(np.split(history[:,:48],2)[::-1])
            eq(read14(bits,62),np.c_[donor,history[:,48:]])
        else:
            size = 16 if kind=='Tail' else int(kind[3:])
            eq(read14(bits,size),history[:,-size:])


def finance(out,s,cfg,labels):
    t = np.arange(1,6145)
    rate = .0005*np.where(t<=192,t/192,.55+.45*np.cos(np.pi*(t-192)/(6144-192)))
    for kind in TRAINED:
        z = s['training'][kind]
        assert z==load(out/(kind+'.json')) and z['setup']==s['setup']
        assert z['final']!=z['initial'] and z['labels']==labels
        assert z['trace']==digest(out/(kind+'.npz')) and z['weights']==digest(out/(kind+'.pt'))
        log = arrays(out/(kind+'.npz'))
        assert log['values'].shape==(6144,2) and np.isfinite(log['values']).all()
        same(log['rates'],rate)
        assert z['writer']==((1536+1)*512+1024+513*28 if kind in MESSAGE else 0)
        assert z['reader']==((28 if kind in MESSAGE else 512)+1)*512+513*512
        assert z['changed']==z['reader']+(0 if kind=='Random' else z['writer'])
        assert set(z['pilots'])=={'1536','6144'}
    assert len({s['training'][k]['initial'] for k in MESSAGE})==1
    assert len({s['training'][k]['features'] for k in ('JointBit','Random','Soft')})==1
    for k in METHODS:
        rec = s['storage'][k]
        fixed = cfg['fixed']
        params = fixed['writer']+fixed['A'] if k in ('JointBit','Random','Soft') else 0
        if k in TRAINED:
            params += s['training'][k]['writer']+s['training'][k]['reader']
        tables = 40000 if k.startswith('Rare') else 10000 if k=='Huffman' else 0
        assert rec['parameters']==params and rec['tables']==tables and rec['model_bytes']==4*params
        assert rec['records']==12288*WIDTH[k]
        assert rec['bytes']==rec['records']+tables+4*params
        assert rec['including_B']==rec['bytes']+4*fixed['B']


def main(out,root):
    cfg,s = load(out/'setup.json'),load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    for k,h in cfg['tables'].items():
        assert h==digest(out/(k+'.bin'))
    freq = np.fromfile(out/'frequency.bin',dtype='<i4')
    book = np.fromfile(out/'lengths.bin',dtype='u1')
    p = root/'exp_00257/001_corpus'
    eq(freq,load(p/'verified.json')['splits']['train']['frequencies'])
    assert book.size==freq.size==10000
    q = root/'exp_00449/001_chain'
    panels = {k:arrays(q/(k+'Rows.npz'))['rows'][:,2:] for k in ('base','other')}
    v = arrays(out/'inputs.npz')
    assert cfg['packet']==digest(out/'inputs.npz')
    eq(v['pilot'],arrays(root/'exp_00453/001_rehearse/inputs.npz')['pilot'][:,2:])
    original = arrays(root/'exp_00440/001_courier/inputs.npz')
    finance(out,s,cfg,recount(root,original,panels,v,cfg))
    print('Training offsets, exposure and byte accounting agree')
    for name,rows in panels.items():
        tags = classes(rows,p)
        assert tuple(z.sum() for z in tags)==((1932,28553) if name=='base' else (791,14670))
        contents(out,s,name,rows[:,:62],book,freq)
        prices = {}
        for label in (*METHODS,*(k+'Swap' for k in MESSAGE)):
            field = name+label
            path = out/(field+'.npz')
            assert digest(path)==s['raw'][field]
            record = arrays(path)
            if label=='Raw16':
                past = arrays(q/(field+'.npz'))
                for k,item in record.items():
                    eq(item,past[k])
            prices[label] = predictions(record,'direct',rows[:,46:])
        verify_report(prices,s['reports'][name],cfg['control'][name],*tags)
        print(name,'serialized fields, suffixes, logit samples, prices and intervals agree')
    reports = list(s['reports'].values())
    for k in MESSAGE:
        assert s['compared'][k]==min((r['compared'][k] for r in reports),key=ORDER.index)
    assert s['learned']==min((r['learned'] for r in reports),key=ORDER.index)
    assert s['decision']==s['compared']['JointBit']
    print('Primary',s['decision'],'learned advantage',s['learned'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))

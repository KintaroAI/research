"""F282. Independent MSB-first string parser and file accounting. CPU only."""
from hashlib import sha256
import heapq
import math
from pathlib import Path
import sys

import numpy as np
from audit257 import digest,load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00270-subword-repair.json'
N = 2048


def reference(counts):
    """Find depths using a parent array. Build a prefix table by depth."""
    n = len(counts)
    q = [(int(w)+1,i,i) for i,w in enumerate(counts)]
    heapq.heapify(q)
    parents = [None]*(2*n-1)
    for i in range(n,2*n-1):
        a,u,x = heapq.heappop(q)
        b,v,y = heapq.heappop(q)
        parents[x] = parents[y] = i
        heapq.heappush(q,(a+b,min(u,v),i))
    heights = [0]*len(parents)
    for j in reversed(range(len(parents)-1)):
        heights[j] = 1+heights[parents[j]]
    lengths = bytes(heights[:n])
    table = {}
    start = 0
    for depth in range(1,max(lengths)+1):
        start *= 2
        for symbol in (i for i,k in enumerate(lengths) if k==depth):
            table[format(start,'0%db'%depth)] = symbol
            start += 1
    assert start==2**max(lengths)
    return lengths,table


def binary(data):
    return ''.join(format(v,'08b') for v in data)


def parse(data,kind,reader,n,width,roots=None,pred=None,book=b'',codes=None):
    assert data[:8]==b'R282'+bytes([1,kind,reader,64])
    assert int.from_bytes(data[8:12],'big')==n and int.from_bytes(data[12:16],'big')==width
    assert data[16:16+len(book)]==book
    p = 16+len(book)
    flag_bytes = math.ceil(n/8) if kind==5 else 0
    flags = binary(data[p:p+flag_bytes])
    assert '1' not in flags[n:]
    p += flag_bytes
    if kind>2:
        ends = [int.from_bytes(data[j:j+4],'big') for j in range(p,p+4*(n+1),4)]
        p += 4*(n+1)
    else:
        ends = [j*(112 if kind==1 else 107) for j in range(n+1)]
    assert ends[0]==0 and p+ends[-1]==len(data)
    if reader:
        lookup = {w.tobytes():y.tolist() for w,y in zip(roots,pred,strict=True)}
        assert all(lookup[w.tobytes()]==y.tolist() for w,y in zip(roots,pred,strict=True))
    restored = []
    repairs = raw = corrected = padding = 0
    for j in range(n):
        row = data[p+ends[j]:p+ends[j+1]]
        assert ends[j]<ends[j+1]
        if kind==1 or (kind==5 and flags[j]=='1'):
            assert len(row)==112
            text = binary(row)
            fields = [int(text[k:k+14],2) for k in range(0,896,14)]
            raw += 1
            tail = ''
        elif kind==2:
            value = int.from_bytes(row,'big')
            assert value<10000**64
            digits = str(value).zfill(256)
            fields = [int(digits[k:k+4]) for k in range(0,256,4)]
            tail = binary(row)[:5]
        elif kind==3:
            text = binary(row)
            fields = []
            start = 0
            for i in range(1,len(text)+1):
                symbol = codes.get(text[start:i])
                if symbol is not None:
                    fields.append(symbol)
                    start = i
                    if len(fields)==64:
                        break
            tail = text[start:]
        else:
            assert len(row)>=width+8
            packet = row[:width]
            assert packet==roots[j].tobytes()
            fields = lookup[packet].copy()
            repairs += 1
            mask = binary(row[width:width+8])
            tail = binary(row[width+8:])
            for i,flag in enumerate(mask):
                if flag=='1':
                    assert len(tail)>=14
                    v = int(tail[:14],2)
                    assert v!=fields[i]
                    fields[i] = v
                    corrected += 1
                    tail = tail[14:]
        assert len(fields)==64 and min(fields)>=0 and max(fields)<10000
        assert len(tail)<8 and '1' not in tail
        padding += len(tail)
        restored.append(fields)
    costs = dict(header=16,flags=flag_bytes,table=len(book),index=4*(n+1) if kind>2 else 0,
                 payload=len(data)-p,padding_bits=padding,direct=raw,repaired=repairs,
                 root_bytes=width*repairs,mask_bytes=8*repairs,correction_bits=corrected*14)
    if kind==5:
        for j,y in enumerate(restored):
            misses = np.count_nonzero(y!=pred[j])
            assert (flags[j]=='0')==(width+8+math.ceil(14*misses/8)<112)
    return np.asarray(restored,dtype='<u2'),costs


def audit(out,f257,f263,f266,f270,f280):
    cfg = load(out/'setup.json')
    s = load(out/'verified.json')
    assert s==load(out/'scores.json') and s['setup']==digest(out/'setup.json')
    spec = load(SPEC)
    assert digest(SPEC)==cfg['spec_sha256'] and digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    for k,v in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==v
    for g,a in zip(spec['input']+spec['control']+spec['measurement'],cfg['observations'],strict=True):
        assert g['metric']==a['metric'] and g['group']==a['group'] and a['count']>=g['min_count']
        assert g['op']=='==' and g['limit']==a['value']==0
    prior = {}
    for number,folder in zip((257,263,266,270,280),(f257,f263,f266,f270,f280),strict=True):
        assert digest(folder/'verified.json')==cfg['f'+str(number)]
        prior[number] = load(folder/'verified.json')
        assert prior[number]==load(folder/'scores.json')
        assert prior[number]['setup']==digest(folder/'setup.json')
    corpus = prior[257]['splits']
    for k in ('train','report'):
        assert digest(f257/(k+'.bin'))==corpus[k]['sha']
    train = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    counts = np.zeros(10000,dtype='i8')
    for i in range(0,len(train),2000000):
        counts += np.bincount(train[i:i+2000000],minlength=10000)
    np.testing.assert_array_equal(counts,corpus['train']['frequencies'])
    assert len(train)==s['train_tokens']
    report = np.fromfile(f257/'report.bin',dtype='<u2')
    ids = np.stack([report[i:i+64] for i in range(0,N*768,768)])
    assert sha256(ids).hexdigest()==cfg['report'] and ids.nbytes==s['uint16_payload']
    prob = (counts+1)/(len(train)+10000)
    ce = -math.fsum(math.log2(prob[i]) for i in ids.ravel())/ids.size
    assert abs(s['ideal_bits_per_id']-ce)<1e-10
    assert abs(s['train_entropy']+math.fsum(p*math.log2(p) for p in prob))<1e-10
    book,table = reference(counts)
    all_files = set()

    def inspect(label,kind,reader=0,width=0,roots=None,pred=None,weights=0):
        f = out/(label+'.r282')
        all_files.add(f.name)
        a = s['files'][label]
        data = f.read_bytes()
        assert sha256(data).hexdigest()==a['sha'] and f.stat().st_size==len(data)==a['total']
        y,costs = parse(data,kind,reader,N,width,roots,pred,book if kind==3 else b'',table)
        np.testing.assert_array_equal(ids,y)
        for k,v in costs.items():
            assert a[k]==v
        assert a['bytes_per_block']==len(data)/N and a['bits_per_id']==8*len(data)/ids.size
        assert a['plus_reader']==len(data)+(weights if costs['repaired'] else 0)
        for key in ('Direct','Radix','Huffman'):
            assert a['saving'][key]==(out/(key+'.r282')).stat().st_size-len(data)
        assert a['saving']['Payload112']==14*ids.size//8-len(data)
        assert a['saving']['AmortizedHuffman']==s['amortized_huffman']-len(data)
        return costs['repaired']>0 and 8*len(data)<14*ids.size

    for k,name in enumerate(('Direct','Radix','Huffman'),1):
        inspect(name,k)
    assert s['amortized_huffman']==s['files']['Huffman']['total']-10000
    passed = {'Repair':[],'Switch':[]}
    original = np.load(f263/'Mean.npz')
    assert digest(f263/'Mean.npz')==prior[263]['updates']['Mean']['raw']
    np.testing.assert_array_equal(original['ids'],ids)
    labels = ['Mean16','Mean8','Mean4','Mean2','Mean1','Sign','Ramp','Two','Trit','Hybrid']
    for reader,name in enumerate(labels,1):
        if reader<=5:
            path = f266/('Mean-root'+name[4:]+'.npz')
            assert digest(path)==prior[266]['raw'][path.name]
            model = f263/'Mean.pt'
            expected = prior[263]['updates']['Mean']['weights']
        else:
            number,base = (270,f270) if reader<=8 else (280,f280)
            path,model = base/(name+'.npz'),base/(name+'.pt')
            info = prior[number]['updates'][name]
            assert digest(path)==info['raw']
            expected = info['weights']
        assert digest(model)==expected
        with np.load(path) as raw:
            roots,pred = raw['wire'],raw['pred']
        if reader==1:
            np.testing.assert_array_equal(original['wire3'],roots)
            np.testing.assert_array_equal(original['pred'][3,0],pred)
        width = roots.shape[1]
        misses = (ids!=pred).sum(1)
        assert s['readers'][name]==dict(width=width,checkpoint_bytes=model.stat().st_size,
            unique=len(set(map(bytes,roots))),acc=1-misses.sum()/ids.size,
            errors=[int((misses==i).sum()) for i in range(65)])
        for k,policy in [(4,'Repair'),(5,'Switch')]:
            if inspect(name+'-'+policy,k,reader,width,roots,pred,model.stat().st_size):
                passed[policy].append(name)
    assert set(s['readers'])==set(labels)
    assert set(s['files'])=={Path(f).stem for f in all_files}
    assert all_files=={f.name for f in out.glob('*.r282')}
    assert s['passed']==passed and s['decision']==('success' if any(passed.values()) else 'negative')
    print('F282 independent reconstruction and cost audit passed',passed)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    audit(*map(Path,sys.argv[1:]))

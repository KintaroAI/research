"""F282. Exact file costs conditional on archived, packet-only greedy decoders."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit257 import load,digest
from subword_corpus import write
import repair_wire as codec

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00270-subword-repair.json'
ORDER = ('Mean16','Mean8','Mean4','Mean2','Mean1','Sign','Ramp','Two','Trit','Hybrid')
WIDTHS = (1024,512,256,128,64,64,64,128,103,96)


def index(packet,pred):
    lookup = {}
    for root,y in zip(packet,pred,strict=True):
        saved = lookup.setdefault(bytes(root),y.copy())
        assert np.array_equal(saved,y)
    return lookup


def sources(f257,f263,f266,f270,f280):
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    modules = ('audit257','subword_corpus','repair_wire','subword_repair','test_subword_repair','audit282')
    setup = dict(spec_sha256=digest(SPEC),numpy=np.__version__,
                 code={k:digest(HERE/(k+'.py')) for k in modules})
    scores = {}
    for key,path in [('f257',f257),('f263',f263),('f266',f266),('f270',f270),('f280',f280)]:
        cfg = load(path/'setup.json')
        record = scores[key] = load(path/'verified.json')
        assert record==load(path/'scores.json') and record['setup']==digest(path/'setup.json')
        for prior in ('f257','f263','f266','f270'):
            if prior in cfg:
                assert setup[prior]==cfg[prior]
        for k,v in cfg['code'].items():
            assert digest(HERE/(k+'.py'))==v
        if path!=f257:
            assert max(load(path/'agreement.json').values())<=1e-5
        setup[key] = digest(path/'verified.json')
    assert scores['f257']['decision']=='success'
    tr = scores['f257']['splits']['train']
    assert digest(f257/'train.bin')==tr['sha']
    assert digest(f257/'report.bin')==scores['f257']['splits']['report']['sha']
    counts = np.array(tr['frequencies'],dtype='i8')
    assert counts.shape==(10000,) and counts.sum()==tr['tokens']
    ids = np.fromfile(f257/'report.bin',dtype='<u2')[np.arange(2048)[:,None]*768+np.arange(64)]
    setup['report'] = sha256(ids).hexdigest()
    mean = scores['f263']['updates']['Mean']
    assert digest(f263/'Mean.npz')==mean['raw'] and digest(f263/'Mean.pt')==mean['weights']
    original = np.load(f263/'Mean.npz')
    np.testing.assert_array_equal(ids,original['ids'])
    readers = {}
    for label,width in zip(ORDER,WIDTHS,strict=True):
        if label.startswith('Mean'):
            key = 'root'+label[4:]
            path = f266/('Mean-'+key+'.npz')
            assert digest(path)==scores['f266']['raw'][path.name]
            model = f263/'Mean.pt'
            acc = scores['f266']['arms']['Mean'][key]['acc']
        else:
            base,src = (f280,'f280') if label in ('Trit','Hybrid') else (f270,'f270')
            path,model = base/(label+'.npz'),base/(label+'.pt')
            info = scores[src]['updates'][label]
            assert digest(path)==info['raw'] and digest(model)==info['weights']
            acc = scores[src]['arms'][label]['acc']
        with np.load(path) as raw:
            roots,pred = raw['wire'],raw['pred']
        assert roots.shape==(2048,width) and roots.dtype==np.uint8
        assert pred.shape==ids.shape and pred.min()>=0 and pred.max()<10000
        assert acc==(pred==ids).mean()
        if label=='Mean16':
            np.testing.assert_array_equal(roots,original['wire3'])
            np.testing.assert_array_equal(pred,original['pred'][3,0])
        table = index(roots,pred)
        np.testing.assert_array_equal([table[bytes(w)] for w in roots[::-1]],pred[::-1])
        readers[label] = (roots,pred,model.stat().st_size)
    return setup,ids,counts,readers


def controls():
    from test_subword_repair import fixtures
    fixtures()
    counts = dict(prior=5,rows=2048,reader=10,patch=3,switch=2,damage=4,direct=2,huffman=2,size=5)
    spec = load(SPEC)
    gates = spec['input']+spec['control']+spec['measurement']
    assert len(counts)==len(gates)
    for g in gates:
        assert g['op']=='==' and g['limit']==0 and counts[g['group']]>=g['min_count']
    return [dict(group=g['group'],metric=g['metric'],value=0,count=counts[g['group']]) for g in gates]


def accounting(kind,n,width=0,errors=None,reader_bytes=0,lengths=None):
    header = codec.HEADER.size
    table = 10000 if kind==codec.HUFFMAN else 0
    flags = (n+7)//8 if kind==codec.SWITCH else 0
    idx = 4*(n+1) if kind>=codec.HUFFMAN else 0
    direct = used = correction = 0
    if kind==codec.DIRECT:
        direct = n
        sizes = np.full(n,896)
    elif kind==codec.RADIX:
        sizes = np.full(n,(10000**64-1).bit_length())
    elif kind==codec.HUFFMAN:
        sizes = lengths.sum(1)
    else:
        patch = (width+8)*8+14*errors
        raw = ((patch+7)//8>=112) & (kind==codec.SWITCH)
        direct = int(raw.sum())
        used = n-direct
        correction = int(14*errors[~raw].sum())
        sizes = np.where(raw,896,patch)
    payload = int(((sizes+7)//8).sum())
    total = header+table+flags+idx+payload
    return dict(header=header,table=table,flags=flags,index=idx,payload=payload,
                root_bytes=width*used,mask_bytes=8*used,correction_bits=correction,
                padding_bits=8*payload-int(sizes.sum()),direct=direct,repaired=used,
                total=total,bytes_per_block=total/n,bits_per_id=total/(8*n),
                plus_reader=total+(reader_bytes if used else 0))


def compare(out,ids,counts,readers,replay):
    n = len(ids)
    book = codec.lengths(counts)
    prob = (counts+1)/(counts.sum()+len(counts))
    files,stats = {},{}
    passed = {'Repair':[],'Switch':[]}
    result = dict(files=files,readers=stats,passed=passed,setup=digest(out/'setup.json'),
                  train_tokens=int(counts.sum()),uint16_payload=2*ids.size,
                  ideal_bits_per_id=float(-np.log2(prob[ids]).mean()),
                  train_entropy=float(-(prob*np.log2(prob)).sum()))

    def check(label,blob,budget,bank):
        path = out/(label+'.r282')
        if not replay:
            with path.open('xb') as f:
                f.write(blob)
        saved = path.read_bytes()
        assert saved==blob and path.stat().st_size==budget['total']
        np.testing.assert_array_equal(codec.decode(saved,bank),ids)
        files[label] = dict(budget,sha=digest(path))
        print(label,budget['total'],'bytes, mean',budget['bytes_per_block'],'repairs',budget['repaired'])

    for label,k in [('Direct',codec.DIRECT),('Radix',codec.RADIX),('Huffman',codec.HUFFMAN)]:
        table = book if k==codec.HUFFMAN else b''
        blob = codec.encode(ids,k,book=table)
        budget = accounting(k,n,lengths=np.frombuffer(book,dtype='u1')[ids])
        check(label,blob,budget,{})
    result['amortized_huffman'] = files['Huffman']['total']-len(book)
    for rid,label in enumerate(ORDER,1):
        packets,pred,weights = readers[label]
        bank = {rid:index(packets,pred)}
        errors = np.count_nonzero(ids!=pred,axis=1)
        width = packets.shape[1]
        stats[label] = dict(width=width,checkpoint_bytes=weights,unique=len(bank[rid]),
                            acc=float((pred==ids).mean()),errors=np.bincount(errors,minlength=65).tolist())
        for policy,k in [('Repair',codec.REPAIR),('Switch',codec.SWITCH)]:
            name = label+'-'+policy
            data = codec.encode(ids,k,rid,packets,pred)
            budget = accounting(k,n,width,errors,weights)
            check(name,data,budget,bank)
            if budget['repaired'] and budget['total']<112*n:
                passed[policy].append(label)
    result['decision'] = 'success' if any(passed.values()) else 'negative'
    for f in files.values():
        f['saving'] = {k:files[k]['total']-f['total'] for k in ('Direct','Radix','Huffman')}
        f['saving']['Payload112'] = 112*n-f['total']
        f['saving']['AmortizedHuffman'] = result['amortized_huffman']-f['total']
    return result


def main(mode,out,*paths):
    assert mode in ('preflight','run','verify')
    setup,ids,counts,readers = sources(*paths)
    setup['observations'] = controls()
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        return write(out/'setup.json',setup)
    assert load(out/'setup.json')==setup
    result = compare(out,ids,counts,readers,mode=='verify')
    print(result['decision'],result['passed'])
    if mode=='run':
        write(out/'scores.json',result)
    else:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    main(sys.argv[1],*map(Path,sys.argv[2:]))

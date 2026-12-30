"""F292. Check artifacts and recount the paired panels without invoking any model."""
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer
import torch

from audit257 import load,digest

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00280-subword-integrity.json'
DEPTH = dict(F259Mean=0,F259Vector=0,F263Mean=3,F263Vector=3,F279Mean=5)
KATE = [8281,9451]
TYPES = np.arange(10000)


def bindings(out,f257,f259,f263,f279):
    report,cfg = load(out/'verified.json'),load(out/'setup.json')
    assert report==load(out/'scores.json') and report['setup']==digest(out/'setup.json')
    task = load(SPEC)
    assert cfg['spec_sha256']==digest(SPEC) and task['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for rule,row in zip(task['input']+task['control']+task['measurement'],cfg['observations'],strict=True):
        assert (rule['metric'],rule['group'])==(row['metric'],row['group'])
        assert rule['limit']==row['value']==0 and row['count']>=rule['min_count']
    for key,h in cfg['code'].items():
        assert digest(HERE/(key+'.py'))==h
    assert set(report['raw'])==set(DEPTH)|{'panel'}
    for key,h in report['raw'].items():
        assert digest(out/(key+'.npz'))==h
    for name in ('train','report'):
        assert digest(f257/(name+'.bin'))==load(f257/'verified.json')['splits'][name]['sha']
    for name,h in load(f257/'setup.json')['artifacts'].items():
        assert digest(f257/name)==h
    for n,path in ((257,f257),(259,f259),(263,f263),(279,f279)):
        old = load(path/'verified.json')
        assert old==load(path/'scores.json') and old['setup']==digest(path/'setup.json')
        assert digest(path/'verified.json')==cfg[f'f{n}']
    tables = {}
    for name,d in DEPTH.items():
        path = {0:f259,3:f263,5:f279}[d]
        arm = name[4:]
        old = load(path/'verified.json')
        info = old['training'] if d==5 else old['updates'][arm]
        h = old['raw']['Trained'] if d==5 else info['raw']
        assert digest(path/('Trained.npz' if d==5 else arm+'.npz'))==h
        weights = path/(arm+'.pt')
        assert digest(weights)==info['weights']
        table = torch.load(weights,map_location='cpu',weights_only=True)['base.table.weight']
        assert table.shape==(14098,256) and torch.isfinite(table).all()
        tables[name] = table[:10000].double().numpy()
        replay = cfg['archive'][name]
        assert .95<=replay['accuracy']<=1 and .99<=replay['agreement']<=1
        assert 0<=replay['different_packets']<=256
        if d!=3:
            assert replay['different_packets']==0 and replay['agreement']==1
        hashes = report['packets'][name]
        assert len(hashes['natural'])==d+1
        assert all(len(bytes.fromhex(x))==32 for x in hashes['natural']+[hashes['probe']])
    return report,tables


def source(panel,f257):
    tokenizer = Tokenizer.from_file(str(f257/'tokenizer.json'))
    carriers = (' Tom saw a cat near the tree.',' Lily found a ball in the grass.',
                ' They went to the park for lunch.',' It was a cold and windy day.')
    assert panel['seeds'].tolist()==[tokenizer.encode(s).ids for s in carriers]
    names = 'Tim Tom Ben Sam Lily Sue Lucy Mia Max Bob Joe Alex Kate Jane Emma Kim'.split()
    assert [[int(i)] for i in panel['actors']]==[tokenizer.encode(' '+n).ids for n in names]
    assert [tokenizer.encode(s).ids for s in (' Kate','Kate')]==[[8281],[9451]]
    counts = np.zeros(10000,dtype='i8')
    train = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    for i in range(0,len(train),4000000):
        counts += np.bincount(train[i:i+4000000],minlength=10000)
    assert counts.sum()==396669301 and np.array_equal(panel['freq'],counts)
    stream = np.fromfile(f257/'report.bin',dtype='<u2')
    assert len(stream)==2029270
    stream = stream[:-214]
    first = np.full(10000,len(stream))
    np.minimum.at(first,stream,np.arange(len(stream)))
    first[first==len(stream)] = -1
    np.testing.assert_array_equal(panel['first'],first)
    seen = TYPES[first>=0]
    assert len(seen)==7808 and np.count_nonzero(counts[seen]>=1000)==5255
    kate = np.where((stream==8281)|(stream==9451))[0]
    assert [(stream[kate]==k).sum() for k in KATE]==[19,3]
    req = np.concatenate([first[seen],kate])
    blocks = sorted(set((req//256).tolist()))
    assert len(blocks)==2841
    assert panel['blocks'].tolist()==blocks
    addresses = np.searchsorted(blocks,req//256)*256+req%256
    np.testing.assert_array_equal(panel['requests'],req)
    np.testing.assert_array_equal(panel['offset'],addresses)
    np.testing.assert_array_equal(panel['rows'],stream.reshape(-1,256)[blocks])
    return stream


def bands(panel):
    f = panel['freq']
    eligible = np.setdiff1d(np.where(f>=1000)[0],panel['actors'])
    assert len(eligible)==5281
    result = dict(all=TYPES,primary=eligible)
    cut = np.searchsorted([1,100,1000,10000],f,side='right')
    for k,key in enumerate(('unused','few','hundreds','thousands','common')):
        result[key] = TYPES[cut==k]
    return result


def rate(a):
    return int(np.count_nonzero(a))/a.size if a.size else None


def common(a):
    if not a.size:
        return []
    ids,idx,num = np.unique(a.ravel(),return_counts=True,return_index=True)
    order = np.lexsort((idx,-num))[:5]
    return np.column_stack([ids[order],num[order]]).tolist()


def check_files(data,d):
    for key in ('pred','ties','rank'):
        assert data[key].shape==(10000,4,8) and data[key].dtype==np.uint16
    assert data['natural'].shape==(d+1,7830) and data['natural'].dtype==np.uint16
    assert data['pred'].max()<10000 and data['natural'].max()<10000
    r,t = data['rank'].astype(int),data['ties'].astype(int)
    p = data['pred']
    assert r.min()>=1 and t.min()>=1 and (r+t).max()<=10001
    assert np.all((p!=TYPES[:,None,None])|(r==1))
    tied_miss = (p!=TYPES[:,None,None])&(r==1)
    assert np.all(~tied_miss|((t>1)&(p<TYPES[:,None,None])))
    names = [('probe_sample',256)]+[(f'wire{k}',256>>k) for k in range(d+1)]
    for name,n in names:
        raw = data[name]
        assert raw.shape==(n,1024) and raw.dtype==np.uint8
        vectors = raw.view('<f2').reshape(-1,256).astype(float)
        np.testing.assert_allclose((vectors**2).sum(axis=1),1,atol=.002,rtol=0)


def recount(panel,data):
    chosen = data['pred'].reshape(10000,32)
    ok = chosen==TYPES[:,None]
    hits = ok.sum(1)
    first = panel['first']
    seen = TYPES[first!=-1]
    total = len(seen)
    real = data['natural'][:,:total]==seen[None,:]
    natural = np.zeros(10000,bool)
    natural[seen] = real[0]
    summary = {}
    for key,ids in bands(panel).items():
        col = np.searchsorted(seen,ids[first[ids]!=-1])
        pos = first[seen[col]]%8
        points = real[:,col]
        levels = []
        for d,row in enumerate(points):
            shift = row.astype(int)-points[0]
            levels.append(dict(width=8*2**d,accuracy=rate(row),correct=int(row.sum()),
                               down=int((shift==-1).sum()),up=int((shift==1).sum()),
                               position=[rate(row[pos==p]) for p in range(8)]))
        rank,ties = data['rank'][ids],data['ties'][ids]
        h = ok[ids]
        counts = [int((hits[ids]==k).sum()) for k in range(33)]
        summary[key] = dict(ids=len(ids),accuracy=rate(h),missed=counts[0],perfect=counts[-1],
            histogram=counts,first_missed=int((h[:,::8].sum(1)==0).sum()),
            position=[rate(h[:,p::8]) for p in range(8)],top5=rate(rank<6),ties=rate(ties>=2),
            tied_top=int(((rank==1)&(ties>=2)).sum()),fallback=common(chosen[ids][~h]),
            observed=len(col),natural=levels)
    expected = panel['rows'].ravel()[panel['offset']]
    for k in KATE:
        ix = np.where(expected[total:]==k)[0]+total
        pred = data['natural'][:,ix]
        summary[str(k)] = dict(count=len(ix),positions=panel['requests'][ix].tolist(),
            synthetic=[int(ok[k,p::8].sum()) for p in range(8)],fallback=common(chosen[k]),
            natural=[int((row==k).sum()) for row in pred],chosen=pred.tolist())
    return summary,(hits,ok[:,::8].sum(1),natural)


def decision(row):
    n = row['lost']
    if n<(row['ids']+199)//200 or n<=row['gained']:
        return 'negative'
    if row['represented']<20:
        return 'inconclusive'
    return 'success' if row['confirmed']/row['represented']>=.5 else 'negative'


def check_pair(pair,panel,a,b,after,left,right):
    x,fx,nx = a
    y,fy,ny = b
    left,right = left.astype(float),right.astype(float)
    pre = np.sqrt(np.sum(left**2,axis=1))
    post = np.sqrt(np.sum(right**2,axis=1))
    movement = dict(before=pre,after=post,ratio=post/pre,move=np.sqrt(((left-right)**2).sum(1)),
                    cosine=((left/pre[:,None])*(right/post[:,None])).sum(1))
    for band,ids in bands(panel).items():
        scores = dict(pair[band])
        table = scores.pop('table')
        lost = ids[(x[ids]>23)&(y[ids]==0)]
        gained = ids[(y[ids]>23)&(x[ids]==0)]
        stable = ids[np.minimum(x[ids],y[ids])>=24]
        change = ny.astype(int)-nx
        expected = dict(ids=len(ids),lost=len(lost),gained=len(gained),
            first_lost=int(((fx[ids]>2)&(fy[ids]==0)).sum()),
            first_gained=int(((fy[ids]>2)&(fx[ids]==0)).sum()),
            lost_ids=lost.tolist(),recovered_ids=gained.tolist(),
            represented=int((panel['first'][lost]!=-1).sum()),confirmed=int((change[lost]==-1).sum()),
            natural_loss=int((change[ids]==-1).sum()),natural_gain=int((change[ids]==1).sum()),
            fallback=common(after['pred'][lost]))
        assert expected==scores,band
        for name,group in dict(all=ids,lost=lost,gained=gained,intact=stable).items():
            assert table[name]['n']==len(group)
            for k,v in movement.items():
                if len(group):
                    np.testing.assert_allclose(table[name][k],v[group].mean(),rtol=0,atol=1e-12)
                else:
                    assert table[name][k] is None
    assert pair['decision']==decision(pair['primary'])


def check_examples(f257,stream,panel,examples,banks):
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    def piece(i):
        s = pieces[i]
        return dict(id=int(i),value=s.decode('utf8','backslashreplace'),hex=s.hex())
    assert [x['id'] for x in examples[:2]]==KATE
    for row in examples:
        k = row['id']
        index = int(panel['first'][k])
        assert index==row['first'] and row['frequency']==int(panel['freq'][k])
        for key,want in piece(k).items():
            assert row[key]==want
        if index>=0:
            start = index-index%8
            text = b''.join([pieces[j] for j in stream[start:start+8]])
            assert text.decode('utf8','backslashreplace')==row['context'] and row['position']==index%8+1
        for name,data in banks.items():
            guess = data['pred'][k].ravel()
            answer = row['readers'][name]
            assert answer['position_hits']==[int((guess[j::8]==k).sum()) for j in range(8)]
            assert answer['fallback']==[dict(**piece(i),n=n) for i,n in common(guess[guess!=k])]
            if index>=0:
                col = np.flatnonzero(panel['requests'][:7808]==index).item()
                assert answer['natural']==[piece(i) for i in data['natural'][:,col]]


def main(out,f257,f259,f263,f279):
    record,tables = bindings(out,f257,f259,f263,f279)
    with np.load(out/'panel.npz') as f:
        panel = dict(f)
    stream = source(panel,f257)
    banks,marks = {},{}
    for label,d in DEPTH.items():
        with np.load(out/(label+'.npz')) as f:
            data = banks[label] = dict(f)
        check_files(data,d)
        summary,marks[label] = recount(panel,data)
        assert record['arms'][label]==summary,label
    for key,a,b in [('Mean','F259Mean','F263Mean'),('Vector','F259Vector','F263Vector'),
                    ('Deep','F263Mean','F279Mean')]:
        check_pair(record['paired'][key],panel,marks[a],marks[b],banks[b],tables[a],tables[b])
    check_examples(f257,stream,panel,record['examples'],banks)
    assert record['decision']==record['paired']['Mean']['decision']
    print('F292 verified all 320,000 markers per reader, first occurrences, tied tables and verdict',record['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==6
    main(*map(Path,sys.argv[1:]))

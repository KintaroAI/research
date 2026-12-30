"""F292. All text IDs in fixed contexts and their first occurrences in open stories."""
from collections import Counter
import numpy as np
from tokenizers import Tokenizer

from audit257 import load

CARRIERS = [' Tom saw a cat near the tree.',' Lily found a ball in the grass.',
            ' They went to the park for lunch.',' It was a cold and windy day.']
NAMES = 'Tim Tom Ben Sam Lily Sue Lucy Mia Max Bob Joe Alex Kate Jane Emma Kim'.split()
READERS = dict(F259Mean=0,F259Vector=0,F263Mean=3,F263Vector=3,F279Mean=5)
CHAINS = dict(Mean=('F259Mean','F263Mean'),Vector=('F259Vector','F263Vector'),
              Deep=('F263Mean','F279Mean'))
KATE = (8281,9451)
IDS = np.arange(10000)


def bands(freq,actors):
    result = dict(all=IDS>=0,primary=(freq>=1000)&~np.isin(IDS,actors))
    for name,lo,hi in [('unused',0,1),('few',1,100),('hundreds',100,1000),
                       ('thousands',1000,10000),('common',10000,np.inf)]:
        result[name] = (freq>=lo)&(freq<hi)
    return result


def markers(seeds):
    x = np.broadcast_to(seeds[None,:,None,:],(10000,4,8,8)).copy()
    x[:,:,np.arange(8),np.arange(8)] = IDS[:,None,None]
    return x.reshape(-1,8)


def sources(f257):
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    seeds = np.array([tok.encode(t).ids for t in CARRIERS],dtype='<u2')
    actors = np.array([tok.encode(' '+s).ids for s in NAMES])
    assert seeds.shape==(4,8) and actors.shape==(16,1)
    actors = actors.ravel()
    assert tok.encode(' Kate').ids==[8281] and tok.encode('Kate').ids==[9451]
    freq = np.array(load(f257/'verified.json')['splits']['train']['frequencies'])
    assert len(freq)==10000 and freq.sum()==396669301
    report = np.memmap(f257/'report.bin',mode='r',dtype='<u2')
    assert len(report)==2029270 and len(report)%256==214
    stream = report[:len(report)//256*256]
    ids,occ = np.unique(stream,return_index=True)
    assert len(ids)==7808 and (freq[ids]>=1000).sum()==5255
    assert bands(freq,actors)['primary'].sum()==5281
    kate = np.flatnonzero(np.isin(stream,KATE))
    assert [(stream[kate]==k).sum() for k in KATE]==[19,3]
    first = np.full(10000,-1,dtype='i8')
    first[ids] = occ
    # The first Kate row also appears in the separate diagnostics.
    requests = np.r_[occ,kate]
    blocks,local = np.unique(requests//256,return_inverse=True)
    rows = stream.reshape(-1,256)[blocks]
    offset = local*256+requests%256
    assert len(blocks)==2841 and np.array_equal(rows.ravel()[offset],stream[requests])
    return dict(seeds=seeds,actors=actors,freq=freq,first=first,requests=requests,
                blocks=blocks,rows=rows,offset=offset)


def rate(x):
    return float(np.mean(x)) if x.size else None


def top(x):
    return [list(z) for z in Counter(x.tolist()).most_common(5)]


def overview(panel,bank):
    pred,ranks,natural = (bank[k] for k in ('pred','rank','natural'))
    correct = pred==IDS[:,None,None]
    good = correct.sum((1,2))
    n = int((panel['first']>=0).sum())
    expected = panel['rows'].ravel()[panel['offset']]
    nat = natural==expected
    out = {}
    for label,mask in bands(panel['freq'],panel['actors']).items():
        ix = mask[expected[:n]]
        first = nat[:,:n][:,ix]
        acc = correct[mask]
        count = good[mask]
        out[label] = dict(ids=int(mask.sum()),accuracy=rate(acc),
            missed=int((count==0).sum()),perfect=int((count==32).sum()),
            histogram=np.bincount(count,minlength=33).tolist(),
            first_missed=int((~acc[:,:,0].any(1)).sum()),
            position=acc.mean((0,1)).tolist(),top5=rate(ranks[mask]<=5),
            ties=rate(bank['ties'][mask]>1),tied_top=int(((ranks[mask]==1)&(bank['ties'][mask]>1)).sum()),
            fallback=top(pred[mask][~acc]),observed=int(ix.sum()),
            natural=[dict(width=8<<k,accuracy=rate(row),correct=int(row.sum()),
                          down=int((first[0]&~row).sum()),up=int((~first[0]&row).sum()),
                          position=[rate(row[panel['requests'][:n][ix]%8==j]) for j in range(8)])
                     for k,row in enumerate(first)])
    for k in KATE:
        ix = np.flatnonzero(expected[n:]==k)+n
        out[str(k)] = dict(count=len(ix),positions=panel['requests'][ix].tolist(),
                           synthetic=correct[k].sum(0).tolist(),fallback=top(pred[k].ravel()),
                           natural=nat[:,ix].sum(1).tolist(),chosen=natural[:,ix].tolist())
    return out


def verdict(row):
    if 200*row['lost']<row['ids'] or row['lost']<=row['gained']:
        return 'negative'
    if row['represented']<20:
        return 'inconclusive'
    return 'success' if row['confirmed']*2>=row['represented'] else 'negative'


def movement(left,right):
    a,b = (v.astype('f8') for v in (left,right))
    l,r = (np.linalg.norm(x,axis=1) for x in (a,b))
    assert (l>0).all() and (r>0).all()
    return dict(before=l,after=r,ratio=r/l,move=np.linalg.norm(b-a,axis=1),
                cosine=(a*b).sum(axis=1)/(l*r))


def paired(panel,left,right,a,b):
    def rows(record):
        hit = record['pred']==IDS[:,None,None]
        natural = np.zeros(10000,dtype=bool)
        observed = IDS[panel['first']>=0]
        natural[observed] = record['natural'][0,:len(observed)]==observed
        return hit.sum((1,2)),hit[:,:,0].sum(1),natural
    x,x1,nx = rows(left)
    y,y1,ny = rows(right)
    loss = (x>=24)&(y==0)
    gain = (x==0)&(y>=24)
    changes = movement(a,b)
    out = {}
    for label,mask in bands(panel['freq'],panel['actors']).items():
        subset = mask&loss
        control = mask&(x>=24)&(y>=24)
        actual = mask&(panel['first']>=0)
        out[label] = dict(ids=int(mask.sum()),lost=int(subset.sum()),gained=int((mask&gain).sum()),
            first_lost=int((mask&(x1>=3)&(y1==0)).sum()),first_gained=int((mask&(y1>=3)&(x1==0)).sum()),
            lost_ids=IDS[subset].tolist(),recovered_ids=IDS[mask&gain].tolist(),
            represented=int((actual&loss).sum()),confirmed=int((subset&nx&~ny).sum()),
            natural_loss=int((mask&nx&~ny).sum()),natural_gain=int((mask&ny&~nx).sum()),
            fallback=top(right['pred'][subset].ravel()),
            table={category:dict(n=int(selected.sum()),**{k:rate(v[selected]) for k,v in changes.items()})
                   for category,selected in [('all',mask),('lost',subset),('gained',mask&gain),('intact',control)]})
    out['decision'] = verdict(out['primary'])
    return out


def examples(f257,panel,banks,records):
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    def string(seq):
        return b''.join(pieces[k] for k in seq).decode('utf-8','backslashreplace')
    def piece(k):
        return dict(id=int(k),value=string([k]),hex=pieces[k].hex())
    chosen = dict.fromkeys(KATE)
    for label in CHAINS:
        for band in ('primary','all'):
            ids = records[label][band]['lost_ids']
            for k in sorted(ids,key=lambda x:(-int(panel['freq'][x]),x))[:6]:
                chosen[k] = None
    result = []
    observed = np.flatnonzero(panel['first']>=0)
    for k in chosen:
        row = dict(**piece(k),frequency=int(panel['freq'][k]),first=int(panel['first'][k]),readers={})
        if row['first']>=0:
            address = int(np.searchsorted(observed,k))
            pos = int(panel['offset'][address])
            leaf = panel['rows'].reshape(-1,8)[pos//8].copy()
            row.update(context=string(leaf),position=pos%8+1)
        for name,bank in banks.items():
            pred = bank['pred'][k]
            sample = dict(position_hits=(pred==k).sum(axis=0).tolist(),
                          fallback=[dict(**piece(i),n=n) for i,n in top(pred[pred!=k])])
            if row['first']>=0:
                sample['natural'] = [piece(i) for i in bank['natural'][:,address]]
            row['readers'][name] = sample
        result.append(row)
    return result

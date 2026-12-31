"""F562. Reconstruct every growing prefix read directly from IDs, without native code."""
from collections import Counter,defaultdict
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import digest,load
from audit472 import events
from audit524 import archive,close
import recsa_livepost_data as data

eq=np.testing.assert_array_equal
STOPS=(1024,4096,16384,49152)
ORDER=['Original','Eager','Query']


def fingerprint(a):
    return sha256(np.ascontiguousarray(a)).hexdigest()


def recover(prefix,q,words,df,lists):
    matched=sorted((df[k],k) for k in q if k in df)
    visited=[j for _,k in matched[:16] for j in lists[k]]
    candidates=set(visited)
    before=len(candidates)
    for j in range(16):
        if len(candidates)>=16:
            break
        candidates.add(j)
    weights={k:math.log2((prefix+1)/(f+1)) for f,k in matched}
    pairs=[]
    size=hits=0
    for address in candidates:
        phrase=words[address]
        common=q&phrase
        hits+=len(common)
        size+=len(phrase)
        pairs.append((-math.fsum(weights[t] for t in common),address))
    pairs.sort()
    ids=np.full(256,-1,'i4')
    values=np.zeros(256,'f8')
    score,address=zip(*pairs)
    ids[:len(pairs)]=address
    values[:len(pairs)]=np.negative(score)
    work=[len(q),min(16,len(matched)),len(visited),before,len(candidates)-before,size,hits]
    return ids,values,np.array(work,'i4'),np.uint32(len(matched))


def compiled_space(row,n,keys,links,mode):
    assert row['rows']==n and row['keys']==keys and row['links']==links
    cap=max(16,1<<(((4*keys+2)//3-1).bit_length()))
    assert row['obj']>0 and row['table']==cap*16 and row['post']==8*(1<<(links-1).bit_length())
    if mode=='Original':
        assert row['weights']>16*n
    else:
        assert row['weights']==16*49153


def chronological(bank,raw,stream,log,cold):
    text,queries,letters,final=bank
    records=[events(a,letters) for a in text]
    words=[events(a,letters) for a in queries]
    counter,posts=Counter(),defaultdict(list)
    count=0
    material={'':[],'window_':[]}
    checkpoints={n-128 for n in STOPS}|set(STOPS)
    addresses={n+i-127:j*128+i for j,n in enumerate(STOPS) for i in range(128)}
    for n,terms in enumerate(records,1):
        for t in terms:
            counter[t]+=1
            if counter[t]<=16:
                posts[t].append(n-1)
                count+=1
        if n in checkpoints:
            for end in STOPS:
                if n not in (end-128,end):
                    continue
                field='end' if n==end else 'prior'
                for row in log[str(end)]['rounds']:
                    for name,times in row['times'].items():
                        compiled_space(times[field],n,len(counter),count,name)
        if n%16==0:
            i=n//16-1
            material[''].append(recover(n,words[i],records,counter,posts))
        if n in addresses:
            i=addresses[n]
            material['window_'].append(recover(n,words[i],records,counter,posts))
    for prefix,rows in material.items():
        for name,col in zip(('pool','scores','work','calls'),zip(*rows),strict=True):
            eq(np.array(col),raw[prefix+name],strict=True)
    # The sorted snapshot determines every final rank, as does the last live query.
    snapshot=np.full((len(counter),18),0xffffffff,'u4')
    for j,(k,f) in enumerate(sorted(counter.items())):
        snapshot[j,:2]=k,f
        snapshot[j,2:2+len(posts[k])]=posts[k]
    assert fingerprint(snapshot)==stream['snapshot']
    for name in ('pool','scores','work'):
        eq(raw[name][-1],final[name][-1])
    assert stream['query_calls']==int(raw['calls'].sum()) and stream['max_calls']==int(raw['calls'].max())
    assert stream['first']['rows']==stream['first']['keys']==stream['first']['links']==0
    assert stream['first']['weights']==16*49153 and stream['first']['table']==16*16
    for k,v in stream['cold'].items():
        assert cold[k]==v
    compiled_space(stream['final'],len(records),len(counter),count,'Query')
    return all(stream['final'][k]<=cold[k] for k in ('table','post','weights'))


def check_windows(rows,raw,arrivals):
    assert len(arrivals['insert'])==49152 and len(arrivals['query'])==3072
    assert min(arrivals['insert'])>0 and min(arrivals['query'])>0
    for j,n in enumerate(STOPS):
        section=slice(j*128,(j+1)*128)
        log=rows[str(n)]
        assert len(log['rounds'])==6
        for field,h in log['marks'].items():
            assert h==fingerprint(raw['window_'+field][section])
        for i,r in enumerate(log['rounds']):
            base=ORDER if i<3 else ORDER[::-1]
            offset=i%3
            assert r['order']==base[offset:]+base[:offset]
            assert set(r['times'])==set(ORDER)
            for k,t in r['times'].items():
                inserted=sum(range(n-127,n+1)) if k!='Query' else 0
                read=int(raw['window_calls'][section].sum()) if k=='Query' else 0
                assert t['insert_calls']==inserted and t['query_calls']==read
                for stage in ('insert','query'):
                    assert min(t[stage])>0 and len(t[stage])==128


def check_time(report,logs,panel):
    for n in map(str,STOPS):
        arms=report[panel][n]
        total={}
        for method in ORDER:
            samples=[]
            for i in range(6):
                banks=[logs[panel+str(b)][n]['rounds'][i]['times'][method] for b in range(2)]
                calls=np.array([[v['insert'],v['query']] for v in banks])
                samples.append(np.vstack([calls[0].T,calls[1].T]))
            calls=np.stack(samples)
            assert calls.shape==(6,256,2)
            for k,v in [('insert',calls[:,:,0]),('query',calls[:,:,1]),('total',calls.sum(axis=2))]:
                saved=arms[method][k]
                combined=total[method,k]=v.sum(axis=1)
                close(saved['ns'],np.quantile(combined,.5))
                close([saved['p50'],saved['p99'],saved['peak']],np.percentile(v,[50,99,100]))
        for method in ORDER:
            for k in ('insert','query','total'):
                for other in ORDER:
                    ratio=np.median(total[method,k]/total[other,k])
                    close(ratio,arms[method][k]['ratio'][other])
    return bool(np.median(total['Query','insert']/total['Eager','insert'])<=.1 and
                np.median(total['Query','query']/total['Eager','query'])<=1.2 and
                np.median(total['Query','total']/total['Original','total'])<=.5)


def main(out,root):
    torch.set_num_threads(1)
    cfg,paths=data.bind(root)
    setup=load(out/'setup.json')
    result=load(out/'verified.json')
    assert all(setup[k]==v for k,v in cfg.items())
    assert all(v['value']==0 for v in setup['observations'])
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    assert result['time_sha']==digest(out/'timings.json')
    timing=load(out/'timings.json')
    cold=load(paths[550]/'timings.json')['writes']
    space=work=True
    for tag,bank in data.banks(paths):
        raw=archive(out,result,tag)
        history=result['streams'][tag]
        window=timing['windows'][tag]
        space&=chronological(bank,raw,history,window,cold[tag]['cold']['native'])
        work&=history['insert_calls']==0 and history['max_calls']<=191
        check_windows(window,raw,timing['arrivals'][tag])
        print('CPU reproduced each growing query, frequency count and allocation',tag,flush=True)
    speed={panel:check_time(result['results'],timing['windows'],panel) for panel in ('478','542')}
    assert speed==result['speed'] and space==result['space'] and work==result['counts']
    assert result['decision']==('success' if space and work and all(speed.values()) else 'negative')
    print('Verified trial order, stage times, paired ratios and decision.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))

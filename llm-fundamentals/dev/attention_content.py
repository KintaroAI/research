"""F207. Keep the same chronological read budget but sort completed ranges by content."""
import math
from pathlib import Path
import sys
import numpy as np

import attention_idle as idle
import attention_idle_study as old
from attention_idle import B, D, PLAIN, RAW, clock

SPEC=old.HERE.parent/'tasks/00195-attention-content.json'
ARMS=('Time','Random','Value','Key','Now','Slow')
SCHEDULE=dict(Time='Drop',Random='Idle',Value='Idle',Key='Idle',Now='Immediate',Slow='Overload')
KIND=dict(Time='Time',Random='Random',Value='Value',Key='Key',Now='Key',Slow='Key')
FIELDS=('out','final','trace','ns')
N=16


def permute(n,first,width):
    return np.random.default_rng([207,first,width]).permutation(n)


def grouped(x,kind,first,width):
    """Each input is a key and value with the same represented mass."""
    n=len(x)
    if n not in (32,128) or x.shape!=(n,2,D):
        raise ValueError('a packet or two children expected')
    x=x.astype(np.float64,copy=False)
    if kind=='Random':
        x=x[permute(n,first,width)]
    elif kind in ('Key','Value'):
        field=int(kind=='Value')
        for depth in range(4):
            v=x.reshape(1<<depth,-1,2,D)
            keys=v[:,:,field]
            widest=np.ptp(keys,axis=1).argmax(-1)
            j=np.arange(len(v))[:,None]
            order=np.argsort(keys[j,np.arange(v.shape[1]),widest[:,None]],axis=1,kind='stable')
            x=v[j,order]
    elif kind!='Time':
        raise ValueError(kind)
    return x.reshape(N,-1,2,D).mean(axis=1,dtype=np.float64)


class History(idle.Stream):
    def __init__(self,arm):
        self.kind=KIND[arm]
        self.rows=0
        super().__init__(SCHEDULE[arm])

    @property
    def live(self):
        return self.workspace+len(self.raw)*RAW+(len(self.coarse)+len(self.refined))*PLAIN

    def _push(self,index,key):
        if not key:
            return super()._push(index,False)
        size=1
        self.rows+=B
        node=grouped(self.raw[index],self.kind,index,1)
        self.peak=max(self.peak,self.live+PLAIN)
        while self.refined and self.refined[-1][0]==size:
            size*=2
            self.rows+=2*N
            first=index+1-size
            parent=grouped(np.concatenate((self.refined[-1][1],node)),self.kind,first,size)
            self.peak=max(self.peak,self.live+2*PLAIN)
            self.refined.pop()
            node=parent
            self.key_merges+=1
        self.refined.append((size,node))

    def _roots(self):
        end=0
        for j,(size,coarse) in enumerate(self.coarse):
            end+=size
            if end<=self.done:
                assert self.refined[j][0]==size
                coarse=self.refined[j][1]
            yield size,coarse,(size*B//N,)*2

    def trace(self):
        seen=visible=0
        for size,_ in self.coarse:
            seen+=size
            if seen<=self.done:
                visible=seen
        assert seen==self.old
        return (self.done,self.pending,visible,self.peak,self.slots,self.rows)


def replay(z,arm):
    n=len(z)//B
    assert len(z)==n*B and n
    state=History(arm)
    out=np.zeros((n,D))
    trace=np.zeros((n+1,6),dtype=np.int64)
    ns=np.zeros((n+1,3),dtype=np.int64)
    for i,p in enumerate(z.reshape(n,B,3,D)):
        q=p[-1,0]
        start=clock()
        state.arrive(p[:,1:])
        if arm=='Now':
            state.serve(1)
        out[i]=state.read(q)
        ns[i,0]=clock()-start
        trace[i]=state.trace()
        if (i+1)%8==0 and state.arm in idle.SERVICE:
            start=clock()
            state.serve(idle.SERVICE[state.arm])
            ns[i,1]=clock()-start
    if state.pending and state.arm in idle.SERVICE:
        start=clock()
        state.serve(state.pending)
        ns[n,1]=clock()-start
    start=clock()
    final=state.read(q)
    ns[n,2]=clock()-start
    trace[n]=state.trace()
    return dict(out=out,final=final,trace=trace,ns=ns)


def identity(prior,original):
    old.bind(prior)
    assert old.digest(SPEC.with_suffix('.md'))==old.load(SPEC)['plan_sha256']
    q=old.load(original/'verified.json')
    assert q['setup']==old.digest(original/'setup.json')
    assert q['decision']=='negative'
    for k,r in q['cases'].items():
        assert old.digest(original/(k+'.npz'))==r['sha256']
    return dict(spec_sha256=old.digest(SPEC),original=old.digest(original/'verified.json'),
                code={k:old.digest(old.HERE/(k+'.py')) for k in (
                      'attention_content','attention_content_check','attention_idle','attention_idle_study')},
                numpy=np.__version__)


def synthetic():
    # Alternating keys with equal masses. A high query isolates the positive side.
    z=np.zeros((B*10,3,D),np.float32)
    z[:,0,0]=8
    z[:B*8,1,0]=np.tile([16.,-16.],B*4)
    z[:B*8,2,0]=np.tile([1.,-1.],B*4)
    tied=z.copy()
    tied[:,1]=0
    altered=z.copy()
    altered[6*B:,2,1]+=1
    earlier=z.copy()
    earlier[:B,2,0]+=1
    stats={}
    for arm in ARMS:
        before=replay(z,arm)
        x=before['out']
        y=replay(altered,arm)['out']
        damaged=replay(earlier,arm)['out']
        stats[arm]=dict(prefix=float(abs(damaged[0]-x[0]).max()),
                        suffix=float(abs(y[:6]-x[:6]).max()),
                        ties=float(abs(replay(tied,arm)['out']).max()),
                        signal=float(before['final'][0]))
        assert abs(y[-1]-x[-1]).max()>0
    return stats


def preflight(out,prior,original,meta):
    syn=synthetic()
    rare=syn['Key']['signal']-syn['Time']['signal']
    errors=0
    time_error=native=0.
    count=0
    for case in old.CASES:
        with np.load(original/(case+'.npz')) as previous:
            baseline,truth=previous['Never_out'],previous['truth']
        for h,(z,ref) in enumerate(old.heads(prior/'pack',case)):
            a=replay(z,'Time')
            count+=1
            errors+=int(a['trace'][-2,4]!=19232)
            time_error=max(time_error,float(abs(a['out']-baseline[h]).max()))
            native=max(native,float(abs(truth[h]-ref).max()))
    assert count==64
    obs=[('errors','coverage',errors,64),('max','time',time_error,4096),
         ('min','rare',rare,1),('min','prefix',min(r['prefix'] for r in syn.values()),6),
         ('max','suffix',max(r['suffix'] for r in syn.values()),6),
         ('max','native',native,4096),('max','ties',max(r['ties'] for r in syn.values()),6)]
    print(obs)
    old.write(out/'setup.json',dict(**meta,synthetic=syn,observations=[
        dict(metric=k,group=g,value=v,count=n) for k,g,v,n in obs]))


def capture(pack,case):
    records={arm+'_'+k:[] for arm in ARMS for k in FIELDS}
    for h,(z,_) in enumerate(old.heads(pack,case)):
        start=(old.CASES.index(case)*16+h)%len(ARMS)
        for arm in ARMS[start:]+ARMS[:start]:
            a=replay(z,arm)
            for k in FIELDS:
                records[arm+'_'+k].append(a[k])
    return {k:np.stack(v) for k,v in records.items()}


def stats(records,truth):
    r={}
    visible=old.LATE[records['Key_trace'][0,old.LATE,2]>0]
    assert len(visible)==26
    for arm in ARMS:
        y,final,trace,ns=[records[arm+'_'+k] for k in FIELDS]
        assert (trace==trace[:1]).all()
        t=trace[0]
        assert t[-2,4]==19232
        assert (ns[:,:64,0]>0).all()
        if arm in ('Key','Slow'):
            np.testing.assert_array_equal(records['Now_final'],final)
        q=old.quality(y,truth,visible)
        q['visible']=q.pop('provisional_1k')
        q['visible_n']=q.pop('provisional_1k_n')
        rows=int(t[-1,5])
        burst=ns[:,:64,0].reshape(-1,8).sum(1)
        gap=ns[:,7:64:8,1].reshape(-1)
        # Each level compares n entries to find minima and maxima, then sorts one coordinate.
        # Entries in groups of size 128 then 64 then 32 then 16 at leaves, 32..4 at parents.
        key=KIND[arm] in ('Key','Value')
        assert rows in (0,62*128+57*32)
        cost=dict(ordered_entries=rows*4 if key else 0,means=rows*2*D,
                  coordinate_ranges=D*4*rows if key else 0,
                  merge_sort_bound=(62*128*(7+6+5+4)+57*32*(5+4+3+2)) if key else 0)
        r[arm]=dict(quality=q,peak_bytes=int(t[:,3].max()),queue=int(t[:,1].max()),
                    max_wait=int(max(0,t[:,1].max()-1)),visible=len(np.flatnonzero(t[old.LATE,2])),
                    work=cost,slots=int(t[-2,4]),final=old.rrmse(final,truth[:,-1]),
                    active_us=np.percentile(ns[:,:64,0]/1e3,[50,95]).tolist(),
                    gap_ms=float(np.median(gap)/1e6),
                    gap_ratio=float(np.median(gap)/np.median(burst)),
                    maintenance_ms=float(ns[:,:,1].sum(1).mean()/1e6))
    quality={k:v['quality'] for k,v in r.items()}
    x,t,g=[quality[k] for k in ('Key','Time','Random')]
    gates=dict(time=x['late']<=.97*t['late'],random=x['late']<=.97*g['late'],
               tail=x['p95_relative']<=1.05*t['p95_relative'],visible=x['visible']<t['visible'])
    return dict(arms=r,gates=gates,passes=all(gates.values()),cost_concern=r['Key']['gap_ratio']>10)


def run(mode,out,prior,original):
    import attention_content_check as audit
    meta=identity(prior,original)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return preflight(out,prior,original,meta)
    assert mode in ('run','verify')
    q=old.load(out/'setup.json')
    assert all(q[k]==v for k,v in meta.items())
    gates=old.load(SPEC)
    for k in ('input','control','measurement'):
        for gate in gates[k]:
            rec,=[v for v in q['observations'] if all(v[key]==gate[key] for key in ('metric','group'))]
            assert rec['count']>=gate['min_count'] and old.CMP[gate['op']](rec['value'],gate['limit'])
    results={}
    checks={}
    for case in old.CASES:
        path=out/(case+'.npz')
        if mode=='run':
            records=capture(prior/'pack',case)
            np.savez(path,**records)
        with np.load(path) as f:
            records=dict(f)
        with np.load(original/(case+'.npz')) as f:
            truth=f['truth']
        if mode=='verify':
            checks[case]=audit.check(prior/'pack',case,records,truth)
        row=stats(records,truth)
        results[case]=dict(**row,sha256=old.digest(path))
        print(case,{k:round(v['quality']['late'],5) for k,v in row['arms'].items()},row['gates'],flush=True)
    passed=sum(results[k]['passes'] for k in old.CASES if k.startswith('report'))
    result=dict(setup=old.digest(out/'setup.json'),cases=results,
                decision=['negative','inconclusive','success'][passed])
    if mode=='verify':
        assert result==old.load(out/'scores.json')
        old.write(out/'audit.json',checks)
    old.write(out/('verified.json' if mode=='verify' else 'scores.json'),result)
    print(mode,result['decision'])


if __name__=='__main__':
    assert __debug__
    run(sys.argv[1],*map(Path,sys.argv[2:]))

"""F209. Independent static rescoring with centered raw K/V and direct masses."""
from functools import lru_cache

import numpy as np


def dims(name):
    if name.startswith('Time'):
        return int(name[4:]),0
    return 16,2 if name == 'Moment2' else 1


def basis(x,name,head):
    _,rank = dims(name)
    if rank == 0:
        return None,0
    if name == 'Random':
        u = np.random.default_rng([209,head]).standard_normal(64)
        return (u/np.linalg.norm(u))[:,None],0
    q = x[:128,0]
    gram = q.T@q
    fallback = 0
    v = gram @ q.mean(0)
    if np.linalg.norm(v) < 1e-9:
        v = np.eye(64)[0]
        fallback += 1
    u = v/np.linalg.norm(v)
    if rank == 1:
        return u[:,None],fallback
    projection = np.eye(64)-np.outer(u,u)
    v = projection @ (gram @ (projection@q[-1]))
    if np.linalg.norm(v) < 1e-9:
        v = projection[:,np.argmin(abs(u))]
        fallback += 1
    U = np.stack((u,v/np.linalg.norm(v)),axis=1)
    np.testing.assert_allclose(U.T@U,np.eye(2),atol=1e-10,rtol=0.)
    return U,fallback


class Static:
    """The verifier has raw data. Its scans and labels are outside the reader."""
    def __init__(self,z,head):
        self.x = z.astype(float)
        self.head = head
        self.group = lru_cache(maxsize=None)(self._group)
        self.axis = lru_cache(maxsize=None)(self._axis)

    def _axis(self,kind):
        return basis(self.x,kind,self.head)

    def _group(self,lo,hi,g,kind):
        x = self.x[lo:hi,1:].reshape(g,-1,2,64)
        mean = x.mean(1)
        U,_ = self.axis(kind)
        if U is None:
            return mean,None,None,None
        k = x[:,:,0]-mean[:,None,0]
        v = x[:,:,1]-mean[:,None,1]
        z = k @ U
        # These are centered covariance arrays formed directly on raw records.
        cov = z.transpose(0,2,1) @ v / x.shape[1]
        gram = z.transpose(0,2,1) @ z / x.shape[1]
        spread = np.sqrt(np.square(v).sum((1,2))/x.shape[1])
        return mean,cov,gram,spread

    def answer(self,t,arm):
        g,rank = dims(arm)
        kind = ('Time16' if not rank else 'Random' if arm == 'Random' else
                'Moment2' if rank == 2 else 'Moment1')
        U,fallback = self.axis(kind)
        raw = self.x
        end = t*128
        q = raw[end-1,0]
        component = np.zeros(2)
        if rank:
            component[:rank] = q @ U / 8.
            a = component[:rank]
            if arm == 'Previous' and t > 1:
                a = raw[end-129,0] @ U / 8.
        old = max(0,t-2)
        local = raw[old*128:end,1:]
        keys,values,masses = [local[:,0]], [local[:,1]], [np.ones(len(local))]
        history = []
        # Traverse from newest to oldest by stripping the lowest set bit.
        while old:
            start = old & (old-1)
            n = (old-start)*128//g
            mean,cross,gram,spread = self.group(start*128,old*128,g,kind)
            m = np.full(g,float(n))
            v = mean[:,1]
            if rank:
                var = np.einsum('i,gij,j->g',a,gram,a)
                history.append(var)
                b = 1.+.5*var
                delta = np.einsum('i,gij->gj',a,cross)
                if arm != 'Linear':
                    delta /= b[:,None]
                    assert np.all(np.linalg.norm(delta,axis=1) <= spread/np.sqrt(2.)+1e-10)
                if arm not in ('ValueOnly','Linear'):
                    m *= b
                if arm != 'MassOnly':
                    v = v-delta if arm == 'Reverse' else v+delta
            keys.append(mean[:,0])
            values.append(v)
            masses.append(m)
            old = start
        logits = (np.concatenate(keys)@q)/8.
        weights = np.exp(logits-logits.max())*np.concatenate(masses)
        weights /= weights.sum()
        assert abs(weights.sum()-1.) < 1e-12
        return weights@np.concatenate(values),component,list(reversed(history)),fallback

    def close(self):
        self.group.cache_clear()
        self.axis.cache_clear()


def expected(arm,n,fallback):
    g,r = dims(arm)
    w = [133632,135704,137280][r]
    unit = g*[128,194,262][r]*8
    peak = reads = 0
    out = []
    for t in range(1,n+1):
        old = max(0,t-2)
        roots = old.bit_count()
        reads += roots
        raw = min(t,2)*65536
        live = raw+w+roots*unit
        peak = max(peak,live)
        if old:
            extra = (old-1).bit_count()+1+int(old % 2 == 0)
            peak = max(peak,3*65536+w+extra*unit)
        weighted = reads-(old+1)//2 if g == 128 else reads
        slots = (2*t-1)*128+reads*g
        out.append((t,old,old-roots,roots,reads,weighted,slots,reads*g if r else 0,
                    w,raw,roots*unit,live,peak,fallback))
    return np.array(out,dtype=np.int64)


def arithmetic(arm,n,fallback):
    groups,r = dims(arm)
    leaves = max(0,n-2)
    roots = sum(t.bit_count() for t in range(1,leaves+1))
    merges = leaves-leaves.bit_count()
    calibration = 192 if arm == 'Random' else [0,40960,74238+447*fallback][r]
    leaf = 0 if groups == 128 else [16384,49408,82944][r]*leaves
    parent = [256*groups,6208,8384][r]*merges
    build = calibration+leaf+parent
    raw = (n*2-1)*(259*128+67)+64*n
    remote = (259*groups+67)*roots + (groups+1)*(roots-((leaves+1)//2 if groups==128 else 0))
    read = raw+remote
    if r:
        rate = {'Linear':197,'ValueOnly':200,'MassOnly':7,'Moment2':403}.get(arm,202)
        read += n*(260 if r == 2 else 130 if arm == 'Reverse' else 129)+16*roots*rate
    return build,read


def audit(z,head,data,count):
    ref = Static(z,head)
    n = len(z)//128
    worst = 0.
    for arm,r in data.items():
        assert r['out'].shape == (n,64) and r['coeff'].shape == (n,2)
        assert r['variance'].shape == (n,n.bit_length(),16)
        assert r['ns'].shape == (n,2) and np.all(r['ns'] > 0)
        var = np.full_like(r['variance'],-1.)
        for j in range(n):
            out,a,x,fallback = ref.answer(j+1,arm)
            worst = max(worst,float(abs(out-r['out'][j]).max()),float(abs(a-r['coeff'][j]).max()))
            if x:
                var[j,:len(x)] = np.stack(x)
        worst = max(worst,float(abs(var-r['variance']).max()))
        np.testing.assert_array_equal(r['events'],expected(arm,n,fallback))
        costs = count(arm,r['events'][-1])
        assert arithmetic(arm,n,fallback) == (costs['build'],costs['read'])
        assert costs['total'] == costs['build']+costs['read']
    ref.close()
    return worst


def primary(report,data,truth):
    rms,p95,total = {},{},{}
    for arm,r in report['arms'].items():
        y = data[arm+'_out'][:,31:,:]
        target = truth[:,31:,:]
        rms[arm] = np.linalg.norm(y-target)/np.linalg.norm(target)
        relative = np.linalg.norm(y-target,axis=2)/np.maximum(np.linalg.norm(target,axis=2),1e-12)
        p95[arm] = np.quantile(relative,.95)
        assert abs(rms[arm]-r['quality']['late']) <= 1e-12
        assert abs(p95[arm]-r['quality']['p95']) <= 1e-12
        costs = r['cost']
        total[arm] = sum(arithmetic(arm,64,costs['fallbacks']))
        assert total[arm] == costs['work']['total']
        assert costs['peak'] == int(data[arm+'_events'][:,:,-2].max())
        assert abs(costs['timing']['both']['mean_ms']-data[arm+'_ns'].sum()/16e6) < 1e-8
    for arm,t in (('Moment1','Time64'),('Moment2','Time128')):
        decision = (rms[arm] <= min(.97*rms['Time16'],.99*rms[t]) and
                    p95[arm] <= 1.05*min(p95[t],p95['Time16']) and total[arm] <= total[t])
        assert bool(decision) == report['tests'][arm]['passes']

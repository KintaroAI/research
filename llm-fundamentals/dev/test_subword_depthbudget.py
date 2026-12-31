"""F467. Check both panel boundaries from mock model outputs to the final CPU audit."""
import unittest

import numpy as np

import audit467
import depthbudget_index as index
import depthbudget_probe as probe
import subword_depthbudget as run

eq = np.testing.assert_array_equal


def simulated(wave):
    n = wave*384
    addresses = np.array([0,6,12,48*384,52*384,55*384,56*384,60*384,63*384])
    z = np.arange(len(addresses))
    unit = np.ones((len(z),32))
    pairs = []
    for bank in (0,1):
        source = np.where(z%2==bank,addresses,-1)
        active = (source>=0)&(source<n)
        recent = 2*unit
        saved = dict(recent=recent,located=unit)
        rows = dict(asked=z,source=source,recent=recent.mean(1),located=unit.mean(1),
                    rank=np.where(active,1+z,0),checks=2*active)
        for a,bonus in zip(index.ARMS,(0,.01,-.01),strict=True):
            # Force a local route change in one otherwise matched group.
            reached = active & ((z+int(a=='Late'))%3>0)
            addr = np.where(reached,source,4)
            top = np.where((z<3)|(z%2==0),addr,4)
            route = dict(winner=top,visited=np.column_stack((addr,addr+1,addr+2)),
                         final=np.column_stack((top,top+1)),accepted=reached)
            saved[a+'-full'] = unit
            saved[a+'-mix'] = recent-unit*np.where(active,.1+bonus,.004)[:,None]
            run.prior.prior.score_one(rows,a,source,n,route,saved)
            rows[a+'-lost'] = np.where(active,np.where(reached,14,7),0)
        # Permute both banks differently before matching.
        order = np.roll(z,bank+2)
        pairs.append({k:v[order] for k,v in rows.items()})
    return pairs


def reference(banks,wave):
    src = np.r_[banks[0]['source'],banks[1]['source']]
    ix = np.r_[banks[0]['asked'],banks[1]['asked']]
    good = np.sort(ix[(src>=0)&(src<wave*384)])
    order = np.array([[np.flatnonzero((ix==k)&flag).item() for k in good]
                      for flag in (src>=0,src<0)])
    base = {}
    for k in banks[0]:
        values = np.r_[banks[0][k],banks[1][k]][order]
        if k in ('asked','source','recent','located'):
            base[k] = values
        if k.startswith('Even') and k!='Even-lost':
            for prev in ('Catch','Cap','Static'):
                base[k.replace('Even',prev)] = values
    return base


class Controls(unittest.TestCase):
    def test_schedules(self):
        for wave in index.STOPS:
            costs = [index.schedule(wave,k) for k in index.ARMS]
            for k,r in zip(index.ARMS,costs,strict=True):
                audit467.work(wave,k,r)
            eq(sorted(costs[1]['sort']),sorted(costs[2]['sort']))
            self.assertGreater(costs[1]['sort_work'],costs[0]['sort_work'])
            for item in costs:
                self.assertEqual(item['dots'],1184 if wave==56 else 1214)

    def test_random(self):
        # Realistic magnitudes, two tied keys and a deliberately stronger
        # neighbor. Compare with a direct full-rank calculation on each bank.
        rng = np.random.default_rng(4679)
        for wave in index.STOPS:
            n = wave*384
            raw = index.unit(rng.normal(size=(n,128))).astype('f2')
            raw[:2] = raw[2]
            raw[3] = raw[2]*1.5
            ids = np.r_[0,1,3,rng.integers(4,n,size=18)]
            v = raw[ids].copy()
            v[3:] += .15*rng.normal(size=v[3:].shape)
            q = index.unit(v)
            rank,count = index.exact(wave,raw,v,ids)
            eq((rank,count),audit467.ranked(raw,q,ids,n))
            eq(rank[:3],[2,3,1])
            for i,vec in enumerate(q):
                ordered = np.argsort(-(raw*vec).sum(1),kind='stable')
                self.assertEqual(ordered[rank[i]-1],ids[i])
            order = rng.permutation(n).astype('i4').reshape(-1,3)
            tree = index.layers(wave,raw[:sum(index.shape(wave))])
            for a in index.ARMS:
                path,seen,chosen = index.search(wave,a,tree,order,raw,v)
                cut = index.lost(wave,a,order,path,seen,ids)
                ref = audit467.descend(order,tree,q,raw,ids,a)
                for first,second in zip((path,seen,chosen,cut),ref,strict=True):
                    eq(first,second)

    def test_ties(self):
        for wave in index.STOPS:
            n = wave*384
            source = np.array([0,191,192,n-1,-1,n])
            order = np.arange(n,dtype='i4').reshape(-1,3)
            raw = np.zeros((n,128),'f2')
            raw[:,0] = 1.
            v = raw[:len(source)]
            q = index.unit(v)
            tree = index.layers(wave,raw[:sum(index.shape(wave))])
            ranks,counts = index.exact(wave,raw,v,source)
            eq(ranks,[1,192,193,n,0,0])
            eq(counts,[n+1]*4+[0,0])
            eq((ranks,counts),audit467.ranked(raw,q,source,n))
            for a in index.ARMS:
                path,seen,chosen = index.search(wave,a,tree,order,raw,v)
                eq(chosen,np.tile([0,1],(len(v),1)))
                cut = index.lost(wave,a,order,path,seen,source)
                eq(cut,[14,14,13,7,0,0])
                ref = audit467.descend(order,tree,q,raw,source,a)
                for first,second in zip((path,seen,chosen,cut),ref,strict=True):
                    eq(first,second)

    def test_synthetic(self):
        x = {}
        for p in probe.PANELS:
            x[p] = {}
            for wave in index.STOPS:
                banks = simulated(wave)
                old = reference(banks,wave)
                run.check_pair([{k:v for k,v in b.items() if k.startswith('Even') or
                                 k in ('asked','recent','source','located')} for b in banks],old,p,wave)
                result = probe.pair(banks,wave,old,probe.ANCHORS[p])
                record = probe.assess(p,wave,result,1024)
                audit467.check(result,banks,old,p,wave,record,1024)
                x[p][str(wave)] = record
                record['arms']['Even']['all']['chosen'] += 1
                with self.assertRaises(AssertionError):
                    audit467.check(result,banks,old,p,wave,record,1024)
                record['arms']['Even']['all']['chosen'] -= 1
        x['decisions'] = probe.decisions(x)
        audit467.decisions(x)
        self.assertEqual(x['decisions'],dict(Early='success',Late='negative'))

    def test_padding(self):
        for n in (1396,1920):
            for rev in (True,False):
                ix = run.prior.panel.order(n,rev)
                eq(run.restore(ix,ix,n),np.arange(n))
                seq = ix.copy()
                seq[-1] += 1
                with self.assertRaises(AssertionError):
                    run.restore(seq,ix,n)

    def test_verdict(self):
        def example():
            return dict(delta=[.008,.002],coverage=[-.02,-.05],
                        missing=[.01,.001],relative=[-.0001,-.00099])
        for j in (0,1):
            for field,value in [('delta',0.),('coverage',-.021),('missing',-.001),('relative',-.001)]:
                rows = [example(),example()]
                self.assertEqual(probe.verdict(rows),'success')
                rows[j][field][0] = value
                self.assertEqual(probe.verdict(rows),'negative')
                rows = [example(),example()]
                rows[j][field][1] = -.051 if field=='coverage' else value
                state = 'success' if j==1 and field=='delta' else 'inconclusive'
                self.assertEqual(probe.verdict(rows),state)


if __name__=='__main__':
    unittest.main()

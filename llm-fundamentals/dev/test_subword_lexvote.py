"""F472. Causal counts, distinct pair evidence and complete synthetic verdict checks."""
import math
import unittest

import numpy as np

import audit472
import lexvote_index as index
import lexvote_probe as probe
import subword_lexvote as run

eq = np.testing.assert_array_equal


def synthetic(wave,p):
    rng = np.random.default_rng(4724)
    planted = np.array([0,16,32,48,52*384,55*384,56*384,60*384,63*384])
    n = len(planted)
    ids = np.arange(n)
    x = np.ones((n,32))
    banks = []
    for b in (0,1):
        src = np.where(ids%2==b,planted,-1)
        recent,located = 2*x,x
        seen = np.tile(1000+np.arange(192),(n,1))
        hit = (src>=0)&(src<wave*384)
        seen[ids[hit],ids[hit]] = src[hit]
        short = seen[:,:16]
        rows = dict(asked=ids,source=src,recent=recent.mean(1),located=located.mean(1),
                    place=probe.position(short,src))
        score = dict(recent=recent,located=located)
        f = dict(weights=rng.random((n,15,3)),counts=rng.integers(0,6,(n,15,2)))
        q = rng.integers(0,10000,(n,96),dtype='u2')
        for k in index.ARMS:
            final = index.decide(k,short,q,f)
            rows[k+'-slot'] = probe.position(short,final[:,1])
            choose = final[ids,ids%2]
            record = dict(winner=choose,visited=seen,final=final,accepted=ids%3==0)
            score[k+'-full'] = x
            bonus = .02 if k=='Blend' and p=='F460' else .01 if k=='Blend' else 0.
            score[k+'-mix'] = recent-(.05+bonus)*x
            run.original.prior.score_one(rows,k,src,wave*384,record,score)
        order = rng.permutation(n)
        banks.append({k:a[order] for k,a in rows.items()})
    y = np.r_[banks[0]['source'],banks[1]['source']]
    asks = np.r_[banks[0]['asked'],banks[1]['asked']]
    ix = np.array([[np.flatnonzero((asks==j)&mask).item()
                    for j in ids[planted<wave*384]] for mask in (y>=0,y<0)])
    truth = {k:np.r_[banks[0][k],banks[1][k]][ix] for k in banks[0]
             if k in ('asked','source','recent','located') or k.startswith('Even')}
    truth['Static'] = truth['Even']
    return banks,truth


class Controls(unittest.TestCase):
    def test_events(self):
        t = index.Frequencies([k in (1,2) for k in range(10000)])
        x = np.zeros((17,128),'u2')
        x[0,:4] = [1,2,1,2]
        x[1,:2] = [2,1]
        x[2,:2] = [2,0]
        for row in x[:2]:
            t.append(row)
        expected = {1:2,2:2,20002:1,30001:2,30000:1,20000:1}
        self.assertEqual(t.df,expected)
        snapshot = t.snapshot()
        x[3:] = 9
        eq(t.snapshot(),snapshot)
        for row in x[2:]:
            t.append(row)
        query = x[:1,:96]
        f = t.lookup(x,query,np.array([[16,*range(15)]]))
        eq(f['counts'][0,:3],[[2,3],[2,1],[1,1]])
        self.assertAlmostEqual(f['weights'][0,0,1],math.log2(18/3)+math.log2(18/4))
        self.assertAlmostEqual(f['weights'][0,0,2],math.log2(18/2)+2*math.log2(18/3))
        eq(f['counts'][0,3:],0)

    def test_choices(self):
        short = np.tile(np.arange(16),(3,1))
        q = np.zeros((3,96),'u2')
        q[:,0] = [0,13,8]
        weights = np.zeros((3,15,3))
        weights[1,:,0] = np.arange(15)
        weights[2,:,0] = [1,14,15,*range(2,14)]
        info = dict(short=short,weights=weights,counts=weights[:,:,1:])
        for k in index.ARMS:
            out = index.decide(k,short,q,info)
            eq(out,audit472.choice(k,info,q))
            eq(out[:,0],0)
            self.assertEqual(out[0,1],1)
        eq(index.decide('Blend',short,q,info)[:,1],[1,1,2])
        eq(index.decide('Literal',short,q,info)[:,1],[1,15,3])

    def test_cost(self):
        rng = np.random.default_rng(4721)
        x = rng.integers(0,100,(360,128),dtype='u2')
        v = rng.integers(0,100,(16,96),dtype='u2')
        short = np.vstack([rng.permutation(len(x))[:16] for _ in v])
        t = index.Frequencies([k%3==0 for k in range(10000)])
        for row in x:
            t.append(row)
        f = t.lookup(x,v,short)
        features = dict(short=short,df=t.snapshot(),**f)
        check = dict(space=t.space(),cost=index.work(f))
        audit472.recount(check,features,x,v,t.letters,len(v))
        for k in index.ARMS:
            eq(index.decide(k,short,v,f),audit472.choice(k,features,v))

    def test_aggregation(self):
        results = {}
        for p in probe.PANELS:
            results[p] = {}
            for w in probe.STOPS:
                banks,orig = synthetic(w,p)
                table = probe.pair(banks,orig,w)
                result = probe.assess(table,p,w)
                audit472.check(table,orig,banks,p,w,result)
                result['Blend']['all']['gains'] += 1
                with self.assertRaises(AssertionError):
                    audit472.check(table,orig,banks,p,w,result)
                result['Blend']['all']['gains'] -= 1
                results[p][str(w)] = result
        results['decision'] = probe.decision(results)
        audit472.decision(results)
        self.assertEqual(results['decision'],'success')

    def test_limits(self):
        def fresh():
            def case():
                return dict(even=dict(delta=[.01,.005],coverage=[-.02,-.05],
                                      missing=[.001,.0],relative=[.001,.0]),shift=dict(delta=[.01,.004]))
            return {p:{'64':{'Blend':case()}} for p in probe.PANELS}
        for p in probe.PANELS:
            for group,key,pair in [('even','delta',[0.,0.]),('shift','delta',[0.,0.]),
                                   ('even','coverage',[-.021,-.051]),('even','missing',[-.001,-.001]),
                                   ('even','relative',[-.001,-.001])]:
                for j,value in enumerate(pair):
                    x = fresh()
                    x[p]['64']['Blend'][group][key][j] = value
                    x['decision'] = probe.decision(x)
                    audit472.decision(x)
                    fine = p=='F455' and key=='delta'
                    expected = 'negative' if j==0 else 'success' if fine else 'inconclusive'
                    self.assertEqual(x['decision'],expected)


if __name__=='__main__':
    unittest.main()

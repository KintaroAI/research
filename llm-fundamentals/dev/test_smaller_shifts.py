from unittest import TestCase

import numpy as np
import torch

import smaller_shifts as s


class ShiftTests(TestCase):
    def test_each_exchange_is_separate(self):
        values=torch.arange(256)
        for k in s.SWAPS+("ae",):
            y=s.change(values,k)
            i,j=map(ord,k)
            self.assertEqual((int(y[i]),int(y[j])),(j,i))
            self.assertEqual(int((values!=y).sum()),2)
            self.assertTrue(torch.equal(s.change(y,k),values))
        self.assertTrue(torch.equal(s.change(values,"H"),values))
        with self.assertRaises(ValueError):
            s.change(values,"ea")

    def test_train_contexts_and_targets_are_distinct_counts(self):
        x=torch.full((514,129),ord("u"))
        x[:,0]=ord("t")
        x[:,-2:]=ord("n")
        probes={"H":x[:512].clone(),"old-S":x.clone()}
        y,p,r=s.prepare(x,probes,"nt")
        self.assertEqual(r["targets"],1024)
        self.assertEqual(r["contexts"],512)
        self.assertTrue(torch.equal(y,p["H"]))
        self.assertTrue(torch.equal(p["old-S"],x))
        self.assertEqual(int(y[0,0]),ord("n"))
        self.assertEqual(int(x[0,0]),ord("t"))

    def test_strict_thresholds_and_exact_deadline(self):
        for cut in s.CUTS:
            high=np.nextafter(cut,1.)
            self.assertEqual(s.category(16,high,cut),"hit")
            self.assertEqual(s.category(17,high,cut),"delayed")
            self.assertEqual(s.category(None,high,cut),"miss")
            self.assertEqual(s.category(16,cut,cut),"false_early")
            self.assertEqual(s.category(512,cut,cut),"false_late")
            self.assertEqual(s.category(None,cut,cut),"quiet")
        for invalid in (0,513):
            with self.assertRaises(ValueError):
                s.timing(invalid)

    def test_both_classes_required(self):
        def sample(d,k):
            return dict(status={str(c):s.category(k,d,c) for c in s.CUTS})
        a={"io":{"SG":sample(.1,5),"GS":sample(0,None)}}
        scores=s.grade(a,["io"])
        self.assertTrue(scores["0.03"]["reliable"])
        self.assertFalse(scores["0.15"]["covers_both"])
        self.assertFalse(scores["0.15"]["reliable"])
        a["io"]["SG"]=sample(.16,17)
        self.assertFalse(s.grade(a,["io"])["0.03"]["reliable"])

    def test_gate_needs_completed_data_and_four_high_windows(self):
        old=np.ones(8176)
        z=np.ones(512)
        z[0]=3.
        result=s.monitor(old,dict(live=z,saved=z+1))
        self.assertEqual(result["first"],4)
        self.assertEqual(result["streaks"][:5],[1,2,3,4,0])
        self.assertEqual(result["longest"],4)
        # Swapping identities on alternating rows cannot change the score.
        a,b=z.copy(),z.copy()
        a[::2]+=1
        b[1::2]+=1
        self.assertEqual(s.monitor(old,dict(live=a,saved=b)),result)
        b[:5]=0.
        self.assertIsNone(s.monitor(old,dict(live=a,saved=b))["first"])

    def test_alarm_carries_across_seam(self):
        prefix=np.ones(8176)
        prefix[-1]=3.
        vals=np.ones(512)
        result=s.monitor(prefix,dict(live=vals,saved=vals))
        self.assertEqual(result["first"],3)
        self.assertEqual(result["streaks"][:4],[2,3,4,0])
        prefix[-7]=4.
        with self.assertRaises(ValueError):
            s.monitor(prefix,dict(live=vals,saved=vals))

    def test_no_future_dependence(self):
        x=np.ones(512)
        y=x.copy()
        y[250:]=10
        p=np.ones(8176)
        r,t=(s.monitor(p,dict(live=v,saved=v)) for v in (x,y))
        self.assertEqual(r["margins"][:250],t["margins"][:250])
        self.assertEqual(r["streaks"][:250],t["streaks"][:250])
        self.assertEqual(t["first"],254)

    def test_worst_of_four_uses_pair_scores(self):
        tests={k:dict(routed=2.,saved=4.,live=1.) for k in (*s.OLD,"H")}
        end={k:dict(v) for k,v in tests.items()}
        end["end-S"]["routed"]+=.11
        end["H"]["routed"]-=.25
        end["old-G"]["saved"]+=10
        last=dict(probes=end,steps=[7123,7725],result=s.pair.costs(tests,end))
        trace=dict(live=np.ones(512),saved=np.ones(512)*2,choice=np.zeros(512,int),
                   best=np.zeros(512,int),routed=np.ones(512))
        model=dict(initial=tests,at={"512":last},g=0)
        origin=dict(steps={"8192":[6611,7725]},probes={"8192":{k:tests[k] for k in s.OLD}})
        result=s.measure(np.ones(8176),model,trace,origin)
        self.assertEqual(result["worst"],"end-S")
        self.assertEqual(result["status"],{"0.03":"miss","0.15":"quiet"})
        trace["choice"][6]=1
        with self.assertRaises(ValueError):
            s.measure(np.ones(8176),model,trace,origin)

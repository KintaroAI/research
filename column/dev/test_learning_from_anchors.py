"""C83 synthetic checks of assignment, causal labels, propagation and independent replay."""
from copy import deepcopy
from random import Random
import unittest

import learning_from_anchors as p
import check_learning_from_anchors as audit


def fixture():
    rng = Random(991)
    upper = [[p.base.INDEX[tuple(sorted((j,(j+2)%8)))],'0110',False,0] for j in p.N]
    raw = list(range(24))
    # L1 and L2 start with their correct input pairs. The rest use four other senders.
    initial = [[0,1,2,3],[1,2,3,4]]+[[8,10,12,16] for _ in range(6)]
    rows = []
    for i in range(3072):
        x = [rng.randrange(2) for _ in raw]
        y = p.old.relations(x[:8],1)
        rows.append((x,[rng.randrange(2) for _ in range(16)],y,p.old.relations(y,2)))
    return upper,raw,initial,rows


class Teaching(unittest.TestCase):
    def test_placement_uses_connections_and_slot_order(self):
        top,mapping,_,_ = fixture()
        edges = p.graph(top,mapping)
        components,s = p.placements(edges,mapping)
        self.assertEqual(components,[[0,2,4,6],[1,3,5,7]])
        self.assertEqual(s['Split1'],[0,1])
        self.assertEqual(s['Together1'],[0,2])
        mapping[0],mapping[1] = mapping[1],mapping[0]
        components,s = p.placements(p.graph(top,mapping),mapping)
        self.assertEqual(components,[[1,2,4,6],[0,3,5,7]])
        self.assertEqual(s['Together1'],[1,2])
        self.assertEqual(p.source(False,edges[2],{},False),None)
        self.assertEqual(p.source(False,edges[2],{},True),'0')
        self.assertEqual(p.source(False,edges[2],{4},True),'2')
        self.assertEqual(p.source(False,edges[2],{4,0},False),'0')

    def test_local_ready_and_propagation(self):
        top,mapping,initial,rows = fixture()
        anchors = [0,1]
        calls = []
        direct = []
        def scenes():
            for t,(x,noise,y,z) in enumerate(rows[:2048],1):
                def own(k,g):
                    self.assertIn(k,anchors)
                    direct.append((t,k))
                    return g==y[k]
                def upper(k,g):
                    self.assertGreater(t,128)
                    calls.append((t,k))
                    return g==z[k]
                yield x,noise,upper,own
        r,_ = p.train(anchors,False,initial,top,mapping,scenes())
        s = p.assess(r,mapping,anchors,initial,rows,mapping,top)
        self.assertEqual(s,audit.inspect(r,[(x,y,z,h) for x,h,y,z in rows],mapping,initial,top,mapping,anchors,False))
        self.assertEqual(s['costs']['direct'],len(direct))
        self.assertEqual(len(direct),256)
        self.assertEqual(len(calls),s['costs']['queried'])
        self.assertEqual(r['logs'][2]['start'],128)
        self.assertEqual(r['logs'][4]['start'],min(r['logs'][h]['stop'] for h in (2,6)))
        self.assertEqual(s['wrong'],0)
        bad = deepcopy(r)
        bad['logs'][2]['teachers'] = 'd'+bad['logs'][2]['teachers'][1:]
        with self.assertRaises(AssertionError):
            audit.inspect(bad,[(x,y,z,h) for x,h,y,z in rows],mapping,initial,top,mapping,anchors,False)

    def test_seedless_cycle_and_blind_timing(self):
        top,mapping,initial,rows = fixture()
        for early in (False,True):
            anchors = [0,2]
            r,_ = p.train(anchors,early,initial,top,mapping,p.live(rows,anchors))
            stats = p.assess(r,mapping,anchors,initial,rows,mapping,top)
            self.assertEqual(stats,audit.inspect(r,[(x,y,z,h) for x,h,y,z in rows],mapping,initial,top,mapping,anchors,early))
            odd = stats['cells'][1::2]
            if early:
                self.assertGreater(stats['wrong'],0)
                self.assertTrue(all(c['start']==0 for c in odd))
                self.assertGreater(stats['costs']['deliveries'],stats['costs']['queried'])
            else:
                self.assertEqual(stats['wrong'],0)
                self.assertTrue(all(c['start'] is None for c in odd))
                self.assertTrue(all(row[1::2]=='0000' for row in r['outputs']))

    def test_unrequested_label_not_available(self):
        top,mapping,initial,rows = fixture()
        x,extra,reader,direct = next(p.live(rows,[0,1]))
        with self.assertRaises(AssertionError):
            direct(2,0)
        r,_ = p.train([],False,initial,top,mapping,p.live(rows,[]))
        self.assertEqual(r['costs']['active'],0)
        self.assertEqual(r['costs']['external'],0)
        self.assertEqual(r['outputs'],['00000000']*2048)


if __name__=='__main__':
    unittest.main()

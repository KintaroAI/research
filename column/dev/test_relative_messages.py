"""C84 tests using synthetic walks, unknown signs and all 256 starting orientations."""
from copy import deepcopy
from itertools import product
from random import Random
import unittest

import relative_messages as p
import check_relative_messages as audit
from test_reader_feedback import fixture


def synthetic():
    layers,item,_,_ = fixture()
    initial = [[8,9,10,11] for _ in p.N]
    mapping = item['mapping']
    rings = [list(range(i,8,2)) for i in (0,1)]
    rings.sort(key=lambda r:min(mapping[j] for j in r))
    signs = [0,1,1,0,0,0,1,1]
    spec = dict(initial=initial,layout=list(range(24)),signs=signs,components=rings,
                top=layers[8:],mapping=mapping)
    rows = []
    rng = Random(38)
    x = [0]*24
    for i in range(2048):
        if i>=1024:
            x = [rng.randrange(2) for _ in range(24)]
        elif i:
            x[rng.randrange(24)] ^= 1
        y = [x[j]^x[(j+1)%8]^signs[j] for j in p.N]
        rows.append((x.copy(),[rng.randrange(2) for _ in range(16)],y,p.old.relations(y,2)))
    return spec,rows


class Relative(unittest.TestCase):
    def test_all_signs_and_inconsistent_edge(self):
        spec,_ = synthetic()
        wires = p.c83.graph(spec['top'],spec['mapping'])
        for low in product((0,1),repeat=8):
            first = p.old.relations(low,2)
            result = p.propagate(wires,spec['mapping'],first)
            self.assertEqual(result,audit.rounds(spec['mapping'],low))
            offsets = [n for k,n in result[-1]]
            self.assertEqual(p.old.relations(offsets,2),first)
        with self.assertRaises(ValueError):
            p.propagate(wires,spec['mapping'],[1]+[0]*7)

    def test_changes_distinguish_inputs(self):
        sorter = p.Changes()
        a = [0]*24
        sorter.observe(a,1,0)
        b = a.copy()
        b[9] = 1
        sorter.observe(b,1,1)
        c = b.copy()
        c[21] = 1
        sorter.observe(c,0,2)
        self.assertEqual(sorter.counts,[int(j==21) for j in range(24)])

    def test_common_sign_equivalence(self):
        spec,rows = synthetic()
        states = [[p.base.INDEX[tuple(sorted((j,(j+1)%8)))],p.RULES[spec['signs'][j]],False,0] for j in p.N]
        raw = [[0,0] for j in p.N]
        common = [[0,j%2] for j in p.N]
        rec = dict(rounds=[raw,common,common],relative=[p.base.bits([0]*8)]*1024,
                   upper=[p.base.bits(row[3]) for row in rows[:1024]],sent=['0'*8]*1024,
                   logs=[dict(trace=[[[q[0],0],*q[1:]]]*1024,
                              blocks=[dict(state=q,ready=True,seen=128)]*8) for q in states],costs={})
        result = p.evaluate(rec,spec,rows[:1024],rows[1024:])['after']
        self.assertEqual((result['literal'],result['lower'],result['test'],result['exact']),(2048,0,0,8))
        common[3][1] ^= 1
        result = p.evaluate(rec,spec,rows[:1024],rows[1024:])['after']
        self.assertEqual((result['lower'],result['test'],result['exact']),(512,1024,7))

    def test_no_lower_reports_and_independent_replay(self):
        spec,rows = synthetic()
        for arm in p.ARMS:
            shuffled = rows[:1024]
            if arm=='Shuffled':
                seq = shuffled[1:]
                Random(70).shuffle(seq)
                shuffled[1:] = seq
            ordinary = arm=='Ordinary'
            # No lower labels passed even to the adapter.
            stream = p.c81.live([(x,h,None,u) for x,h,y,u in shuffled],False)
            rec,_ = p.train(spec['initial'],spec['top'],spec['mapping'],stream,ordinary)
            measured = p.evaluate(rec,spec,shuffled,rows[1024:])
            def replay(q):
                return audit.inspect(q,shuffled,rows[1024:],spec['top'],spec['mapping'],spec['initial'],
                                     spec['layout'],spec['signs'],spec['components'],ordinary)
            self.assertEqual(measured,replay(rec))
            self.assertEqual(arm=='Shuffled',sum(c['toggles'] for c in measured['cells'])>0)
            if arm=='Change':
                self.assertEqual(measured['after']['exact'],8)
                self.assertGreater(measured['before']['test'],0)
                self.assertEqual(measured['after']['test'],0)
                changed = deepcopy(rec)
                changed['broadcast'][10] = '11111111'
                with self.assertRaises(AssertionError):
                    replay(changed)
                changed = deepcopy(rec)
                changed['rounds'][2][4][1] ^= 1
                with self.assertRaises(AssertionError):
                    replay(changed)


if __name__=='__main__':
    unittest.main()

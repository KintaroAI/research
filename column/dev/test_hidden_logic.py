"""C90. Synthetic tables, controlled walks and corruption checks only."""
from copy import deepcopy
from itertools import product
import unittest

import check_hidden_logic as audit
import hidden_logic as logic
import shared_pairs as c86


def sample():
    spec = dict(ring=[3,0,6,1,7,4,2,5], order=[5,0,7,1,6,2,4,3], codes=list(range(8)))
    raw = [f'{i ^ (i >> 1):08b}'+'0'*16 for i in range(256)]*4
    raw.extend(f'{i%256:08b}{i+1:016b}' for i in range(1024))
    return spec, raw, [tuple(map(int, s)) for s in raw]


class Tables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lookup = audit.catalog()

    def test_rare_signed_patterns(self):
        self.assertEqual({logic.bits(logic.rare(i,x) for x in range(4)) for i in range(8)},
                         {f'{i:04b}' for i in range(16) if i.bit_count() in (1,3)})

    def test_exhaustive_factorizations(self):
        for a,b in product(range(8), repeat=2):
            label = logic.bits(logic.rare(a,x) ^ logic.rare(b,y) for x,y in product(range(4),repeat=2))
            result = audit.decompose(self.lookup,label)
            self.assertEqual(result['ways'],logic.solutions(label))
            self.assertEqual((result['canonical'],result['signed']),(1,4))
            self.assertTrue(result['ways'][0])
        parity = '0110100110010110'
        got = audit.decompose(self.lookup,parity)
        self.assertEqual(got['ways'],logic.solutions(parity))
        self.assertEqual((got['canonical'],got['signed']),(3,12))

    def test_permuted_truth_and_sign_symmetry(self):
        spec,raw,rows = sample()
        ref = logic.reference(spec)
        self.assertEqual(ref,audit.designs(spec['ring'],spec['order'],spec['codes'],self.lookup))
        other = dict(spec,codes=[d^1 for d in spec['codes']])
        for x in rows[:256]:
            low,truth = logic.targets(x,spec)
            changed,equals = logic.targets(x,other)
            self.assertEqual(truth,equals)
            self.assertEqual([1-v for v in low],changed)
        for row in raw[:256]:
            low = audit.lower_values(row,spec['ring'],spec['codes'])
            self.assertEqual(audit.upper_values(low,spec['order']),
                             logic.bits(logic.targets(tuple(map(int,row)),spec)[1]))

    def test_default_credit_and_union(self):
        ref = logic.reference(sample()[0])
        inputs = [g['quartet'] for g in ref['goals']]
        net = dict(inputs=deepcopy(inputs),routes=deepcopy(inputs),senders=[],
                   tables=[g['truth'] for g in ref['goals']],seen=[65535]*8)
        net['seen'][0] ^= 1
        net['inputs'][1][-1] = net['routes'][1][-1] = 23
        paths = logic.assessment(net, ref)[0]
        self.assertEqual(paths,audit.domains(net,ref)[0])
        self.assertEqual((paths[0]['reason'],paths[0]['errors']),('evidence',0))
        self.assertEqual((paths[1]['reason'],paths[1]['domain']),('quartet',32))
        self.assertGreater(paths[1]['errors'],0)
        self.assertTrue(all(p['exact'] for p in paths[2:]))

    def test_grouping_and_tied_rule(self):
        spec,_,_=sample()
        ref=logic.reference(spec)
        counts=[[int(k in g['quartet']) for k in range(24)] for g in ref['goals']]
        for arm in ('Demand','Private'):
            net=c86.connect(counts,arm,c86.lotteries('toy'))
            net.update(rules=[c86.Sender(0).freeze() for _ in net['senders']],
                       tables=['0000']*8,seen=[0]*8)
            paths=logic.assessment(net,ref)[0]
            self.assertEqual(paths,audit.domains(net,ref)[0])
            if arm=='Demand':
                self.assertTrue(all(p['viable'] for p in paths))
                self.assertTrue(any(p['reason']=='tie' for p in paths))
            else:
                self.assertTrue(any(p['reason']=='grouping' for p in paths))


class Practice(unittest.TestCase):
    def test_single_callback(self):
        spec,_,rows = sample()
        stream=logic.practice(rows[:2],spec)
        x,report=next(stream)
        self.assertEqual(report([1]*8), logic.targets(x,spec)[1])
        with self.assertRaises(AssertionError):
            report([0]*8)
        next(stream)
        with self.assertRaises(AssertionError):
            next(stream)

    def test_rebuild_and_corruption(self):
        spec,raw,rows = sample()
        ref=logic.reference(spec)
        low=[audit.lower_values(x,spec['ring'],spec['codes']) for x in raw]
        truth=[audit.upper_values(x,spec['order']) for x in low]
        draws=c86.lotteries('toy')
        for arm in c86.ARMS:
            net,rec=c86.train(logic.practice(rows[:1024],spec),arm,draws)
            stats,_=logic.score(rows,spec,ref,arm,draws,net,rec)
            full=('toy',arm,raw,truth,low,ref,rec,stats)
            audit.verify_arm(*full)
            self.assertEqual(stats['probes'][0]['covered'],0)
            self.assertTrue(all(s=='0'*8 for s in rec['guesses'][:256 if arm=='Direct' else 512]))
            self.assertEqual(stats['costs']['reports'],8192)
            stats['probes'][-1]['errors']+=1
            with self.assertRaises(AssertionError):
                audit.verify_arm(*full)

    def test_probe_independence(self):
        spec,_,rows=sample()
        ref=logic.reference(spec)
        draws=c86.lotteries('toy')
        net,rec=c86.train(logic.practice(rows[:1024],spec),'Demand',draws)
        saved=deepcopy(net)
        other=rows[:1024]+list(reversed(rows[1024:]))
        a,_=logic.score(rows,spec,ref,'Demand',draws,net,deepcopy(rec))
        b,_=logic.score(other,spec,ref,'Demand',draws,net,deepcopy(rec))
        self.assertEqual(net,saved)
        for k in ('costs','live','paths','fit','discovery'):
            self.assertEqual(a[k],b[k])


if __name__ == '__main__':
    unittest.main()

"""C76. Synthetic checks for the split, frozen reuse and choice criteria."""
from collections import Counter
from itertools import product
import unittest

import held_messages as run
import check_held_messages as verify
from test_frozen_messages import model

ORDER = list(range(24))
SLOTS = ORDER[::-1]


class Held(unittest.TestCase):
    def test_two_independent_proofs(self):
        run.prove()
        verify.prove()

    def test_ambiguous_pair_matches_practice_and_reverses(self):
        for held in [True, False]:
            for x in run.support('Ambiguous', held):
                z = run.c74.relations(x, 1)
                target = run.c74.relations(z, 2)
                for i in range(4):
                    self.assertEqual(target[i] ^ target[i+4], held)

    def test_seen_matches_training_and_donor_is_held(self):
        for task in run.SUBSETS:
            used = set()
            data = run.scenes(9999, task, ORDER, used)
            self.assertEqual(len(used), 5120)
            counts = []
            for name, samples in data.items():
                batch = run.c74.datasets(samples, ORDER, SLOTS, model(ORDER, 1))
                self.assertEqual(batch['Learned'], batch['Oracle'])
                hist = Counter(tuple(y) for _, y in batch['Bottom'])
                counts.append(set(hist))
                self.assertEqual(len(hist), 64)
                self.assertEqual(set(hist.values()), {16 if name == 'practice' else 8})
                self.assertEqual([y for _, y in batch['Raw']], [y for _, y in batch['Resampled']])
            self.assertEqual(counts[0], counts[1])
            self.assertEqual(counts[2], counts[3])
            self.assertFalse(counts[0] & counts[2])

    def test_alternative_on_incomplete_lower_path(self):
        stages = {'128': dict(links=[ORDER[:4]]*8)}
        targets = list(model(ORDER, 2))
        leaders = [[key, table, False, 0] for key, table in targets[4:]+targets[:4]]
        rec = dict(stages=stages, end=dict(leaders=leaders))
        details = [{} for _ in range(8)]
        first = run.paths('Unique', rec, details, ORDER, [True]*8)
        self.assertEqual(first, ['unresolved']*8)
        second = run.paths('Ambiguous', rec, details, ORDER, [True]*8)
        self.assertEqual(second, ['alternative']*8)
        third = run.paths('Ambiguous', rec, details, ORDER, [False]+[True]*7)
        self.assertEqual([i for i,x in enumerate(third) if x == 'unresolved'], [2, 4])
        leaders[0][1] = '011.'
        self.assertEqual(run.paths('Ambiguous', rec, details, ORDER, [True]*8)[0], 'unresolved')

    def test_swap_replay_reads_seed_level_positions(self):
        # Leader reads slot 0, a Raw ring position but a Learned distractor.
        for arm in ['Raw', 'Learned']:
            signal = arm == 'Raw'
            stats = dict(conflicts=512, original=512, donor=512*signal, joint=512*signal,
                         flips=512*signal, same_flips=0, all_donor=512*signal, noise_flips=512*(not signal))
            votes = dict(normal=['0'*8]*512, swap=[str(int(signal))*8]*512,
                         noise=[str(int(not signal))*8]*512)
            samples = dict(recipient={arm: [[0]*32]*512}, donor={arm: [[1]*32]*512})
            rec = dict(end=dict(leaders=[[0, '0011', False, 0]]*8))
            task = dict(records={arm: rec}, swaps={arm: votes})
            e = dict(layout=ORDER, mapping=SLOTS, tasks=dict(Unique=task))
            result = dict(receivers=[dict(swaps=stats, test=0)]*8,
                          swaps={k: 8*v for k, v in stats.items()})
            verify.audit_swaps(e, 'Unique', arm, samples, result)

    def test_accept_practice_aliases_and_reject_overstated_transfer(self):
        stats = {}
        margins = {}
        for k in run.ARMS:
            err = 0 if k in ('Oracle', 'Learned') else 2048
            stats[k] = dict(late=dict(errors=err), seen=dict(errors=err), final=dict(errors=2048),
                            swaps=dict(conflicts=2048, joint=0, noise_flips=0),
                            paths=['intended']*4+['alternative']*4)
        for a, b in product(run.ARMS[:2], run.ARMS[2:]):
            margins[a+'-'+b] = {p: dict(saved=2048, lost=0, n=4096) for p in ('late', 'strict', 'seen', 'final')}
        self.assertTrue(run.judge(stats, margins, [True]*8, 'Ambiguous')['passed'])
        self.assertFalse(run.judge(stats, margins, [True]*8, 'Unique')['passed'])
        stats['Raw']['final']['errors'] = 1
        self.assertFalse(run.judge(stats, margins, [True]*8, 'Ambiguous')['valid'])


if __name__ == '__main__':
    unittest.main()

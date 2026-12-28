"""Synthetic C60 checks for timing, events and deployment gates."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase

from early_admission import decision, timeline, totals
from limited_memory import Slot, inspect, learn, offer, permutation, update
from verify_discover_groups import effect


class AdmissionTests(TestCase):
    def setUp(self):
        self.links = {k: list(effect(k)) for k in 'AB'}

    def test_matching_budgets_and_cyclic_victims(self):
        for rule in ('Clock', 'Merit'):
            for interval in (16, 32):
                events, state, costs = [], (), Counter()
                for t in range(1, 1281):
                    slots, counts, c = offer(self.links, rule, state, 0, t, 'ABBAAA',
                                              interval=interval, replacements=39)
                    costs.update(c)
                    if c['evictions']:
                        events.append(t)
                        new = [i for i, slot in enumerate(slots) if slot.n == 0]
                        self.assertEqual(len(new), 1)
                        if rule == 'Clock':
                            self.assertEqual(new[0], (len(events)-1) % 4)
                    state = update(slots, counts, t % 3 == 0)
                self.assertEqual(events, [1+i*interval for i in range(1, 40)])
                self.assertEqual(costs['admissions'], 43)
                self.assertEqual(sum(map(len, state)), 188)
                self.assertTrue(all(Slot.unpack(raw).n >= 1280-events[-1]+1 for raw in state))

    def test_original_spacing_is_unchanged(self):
        args = self.links, 'Merit', 2, ['BBAAAA', 'ABABAB']*48, [1, 0]*48
        old = learn(*args)
        new = learn(*args, interval=32, replacements=39, record_every=16)
        self.assertEqual(old, dict(new, blocks=new['blocks'][1::2]))
        with self.assertRaises(ValueError):
            learn(*args, interval=16, record_every=32)

    def test_score_defeat_and_eviction_are_distinct(self):
        def block(words):
            slots = [Slot(w, permutation(self.links, w), 16, 8, 8, 8, 8-i)
                     for i, w in enumerate(words)]
            return inspect([s.pack() for s in slots])
        # BAA and AAB have the same length and effect. Appending BB changes length.
        blocks = [block(['BAA', 'B']), block(['B', 'AAB']), block(['AAB', 'B']),
                  block(['AABBB', 'B'])]
        self.assertEqual(timeline(self.links, 'AAB', blocks),
                         dict(status=['won','stored','won','absent'], first_win=16, lost_vote=[32]))

    def test_wait_for_never_admitted_and_initial_slot(self):
        snap = dict(present=0, literal=0, effect=0, recovered=0, ties=1, scores={'transfer': 0})
        def cue(entries):
            return dict(snapshots=dict.fromkeys(('64','256','640','1280'), snap), costs={},
                        status=[], admitted=entries, evicted=[], lost_vote=[], payload=188, changes=0)
        report = totals([cue([]), cue([1]), cue([17]), cue([33, 121])])
        self.assertEqual(report['wait'], 1280+16+32)
        self.assertEqual(report['never'], 1)

    def test_speed_cannot_offset_losing_transfer(self):
        def stage(n):
            return dict(recovered=n, unique=4, transfer=384*n, gC=192*n, board=576*n, donor=576*n)
        early = {'256': stage(3), '640': stage(4), '1280': stage(4), 'wait': 64}
        arms = {'Early': early, 'Full': deepcopy(early), 'Early clock': {'1280': stage(3)},
                'Merit': dict(early, wait=96)}
        self.assertFalse(decision(arms)['faster'])
        arms['Merit']['256'] = stage(2)
        self.assertTrue(decision(arms)['adopt'])
        early['1280']['donor'] -= 1
        self.assertTrue(decision(arms)['faster'])
        self.assertFalse(decision(arms)['adopt'])

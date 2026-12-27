from collections import Counter
import unittest

from limited_memory import Slot, PACK, RULES, offer, update, inspect, permutation
from verify_discover_groups import effect


class SmallBankTest(unittest.TestCase):
    def setUp(self):
        self.links = {k: list(effect(k)) for k in 'AB'}

    def state(self):
        return tuple(Slot(k, permutation(self.links,k), 32,16,16,16,xy).pack()
                     for k, xy in zip(('A','B','AB','BA'), (12,2,7,10)))

    def test_payload_and_maximum_age(self):
        original = Slot('BBBBBB', bytes(range(36)),1280,1280,7680,46080,7680)
        self.assertEqual(Slot.unpack(original.pack()), original)
        self.assertEqual(PACK.size,47)

    def test_replacement_is_before_reward_and_selective(self):
        for rule, evicted in [('Merit',1),('Clock',0),('Fixed',None)]:
            slots, counts, cost = offer(self.links, rule, self.state(), 0, 33, 'ABABAA')
            updated = update(slots, counts, 1)
            self.assertEqual(len(updated),4)
            self.assertEqual(cost['evictions'], int(evicted is not None))
            self.assertEqual([i for i,s in enumerate(slots) if s.n == 1],
                             [] if evicted is None else [evicted])

    def test_count_overlap_and_composed_alias(self):
        slots, counts, _ = offer(self.links, 'Full', (), 0, 1, 'AABAAB')
        index = next(i for i,s in enumerate(slots) if s.word == 'AAB')
        self.assertEqual(counts[index], 3)  # AAB twice and BAA once
        self.assertEqual(sum(counts), 21)

    def test_evicted_state_is_lost(self):
        # AA was the oldest slot. Force its eviction and then its return
        # by presenting only A-free and then only B-free choices.
        records = list(self.state())
        records[0] = Slot('AA',permutation(self.links,'AA'),32,5,12,18,3).pack()
        for t, path in ((33,'BBBBBB'),(65,'AAAAAA'),(97,'AAAAAA'),(129,'AAAAAA'),
                        (161,'AAAAAA'),(193,'AAAAAA')):
            slots, counts, _ = offer(self.links, 'Clock', records, 0, t, path)
            records = update(slots, counts, 0)
            if any(s.word=='AA' for s in slots):
                x = next(s for s in slots if s.word=='AA')
                self.assertEqual((x.n,x.y,x.x,x.xx,x.xy),(1,0,5,25,0))
                return
        self.fail('AA was not reoffered')

    def test_matched_budgets_and_ties(self):
        for rule in RULES:
            state = ()
            costs = Counter()
            for t in range(1,65):
                slots,counts,c = offer(self.links,rule,state,0,t,'AAAAAA')
                state = update(slots,counts,0)
                costs.update(c)
            self.assertEqual(costs['windows'], 64*21)
            self.assertEqual(inspect(state)['ties'], len(state))
            self.assertEqual(len(state), 6 if rule=='Full' else 4)

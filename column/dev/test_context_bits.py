"""C107. Packed records, return comparisons and synthetic end-to-end reconstruction."""
from copy import deepcopy
from itertools import product
import json
import unittest

import context_bits as c
import check_context_bits as audit


class TestRecord(unittest.TestCase):
    def test_four_slots_are_independent_and_overwrite(self):
        r = c.Record('Last',0)
        for x in range(4):
            r.observe(x,x,x%2)
        self.assertLess(r.word,2**16)
        self.assertEqual(r.snapshot()['stored'],4)
        word = r.word
        r.observe(0,2,0)
        self.assertEqual(word^(4<<8),r.word)
        self.assertEqual((r.word>>8)&15,8)

    def test_direct_all_patterns(self):
        word = 0
        for key in range(16):
            word = c.put(word,key,key%2)
        self.assertEqual([c.get(word,key) for key in range(16)],[0,1]*8)
        self.assertLess(word,2**32)
        self.assertEqual(c.put(word,0,1),word+1)

    def test_missing_context_then_return(self):
        visits = [(0,0,0),(0,1,0),(1,1,0),(1,0,1),(1,1,0),(3,1,0),(3,0,1)]
        keep = c.Record('Last',0)
        drop = c.Record('Adjacent',0)
        self.assertEqual(''.join(keep.observe(*z) for z in visits),'--.+-.=')
        self.assertEqual(''.join(drop.observe(*z) for z in visits),'--.g-.g')
        self.assertEqual(keep.word,drop.word)
        self.assertEqual(keep.alive,16)
        self.assertEqual(drop.alive,31)
        self.assertEqual(keep.mask,1)
        self.assertEqual(drop.mask,0)

    def test_unwitnessed_silence_is_lost_on_overwrite(self):
        last,first,full = [c.Record(m,1) for m in ('Last','First','Pattern')]
        for r in (last,first,full):
            for x in (1,3,1,0,2):
                r.observe(x,0,int(x!=0))
        self.assertEqual(last.alive,24)
        self.assertEqual(first.word,11)
        before = deepcopy(vars(full))
        self.assertEqual(full.snapshot()['alive'],16)
        self.assertEqual(full.snapshot()['stored'],4)
        self.assertEqual(before,vars(full))

    def test_two_bit_change_can_rule_out_xor_without_silence(self):
        rec = c.Record('Changes',0)
        rec.observe(0,1,0)
        rec.observe(0,3,0)
        rec.observe(1,3,0)
        rec.observe(3,3,0)
        self.assertEqual(rec.observe(3,1,1),'+')
        self.assertFalse(rec.alive & 8)

    def test_every_signed_rule_and_partner(self):
        sequence = [(i,j) for i,j in product(range(4),repeat=2)]
        for own,other,gate in product(audit.prior.TABLES,repeat=3):
            for name in ('Last','First','Adjacent','LastKnown','Pattern'):
                obj = c.Record(name,0)
                for x,b in sequence:
                    obj.observe(x,b,int(gate[int(own[x]+other[b],2)]))
                verdict = c.assess(obj.snapshot(),own)
                if name=='Pattern':
                    self.assertTrue(verdict['unique'])

    def test_no_evidence_and_prior(self):
        for name,start in [('Last',31),('Adjacent',31),('Known',23),('LastKnown',23)]:
            mem = c.Record(name,3)
            mem.observe(3,0,0)
            self.assertEqual(mem.snapshot()['alive'],start)
            self.assertEqual(mem.snapshot()['table'],'1110')


class TestWalk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed,cls.row,cls.history,_ = c.run_layout((107999,None))
        _,row,record,_ = c.prior.run_layout((107999,None))
        cls.legacy = row,record

    def test_reconstruction_and_previous_protocol(self):
        c.check_old(self.legacy,self.row,self.history)
        self.assertEqual(audit.audit_layout((self.seed,self.row,self.history,self.legacy)),self.seed)
        methods = self.row['stats']
        self.assertEqual(methods['Last']['costs']['comparisons'],methods['Adjacent']['costs']['comparisons'])
        self.assertEqual(methods['Last']['costs']['memory'],128)
        self.assertEqual(methods['Pattern']['costs']['memory'],256)
        self.assertEqual(len(self.history['records']['Last']['packets']),512)

    def test_tampered_memory_and_probe(self):
        for key in ('word','alive','mask','probes','packets'):
            history = deepcopy(self.history)
            rec = history['records']['Last']
            if key=='probes':
                rec[key]='broken'
            elif key=='packets':
                rec[key][3]='broken'
            else:
                rec['lower']['512'][0][key] ^= 1
            with self.assertRaises(AssertionError):
                audit.audit_layout((self.seed,self.row,history,None))

    def test_decision_and_combined_accounting(self):
        rows = {str(i):self.row for i in sum(c.GROUPS.values(),())}
        records = {k:self.history for k in rows}
        summary = c.summarize(rows,records)
        summary['groups'] = json.loads(c.encode(summary['groups']))
        summary['arms'] = list(summary['arms'])
        audit.validate(summary,records)
        summary['decision']['Adjacent'] = not summary['decision']['Adjacent']
        with self.assertRaises(AssertionError):
            audit.validate(summary,records)


if __name__=='__main__':
    unittest.main()

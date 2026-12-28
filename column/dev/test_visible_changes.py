"""Structural checks and held-away synthetic walks for C105."""
from copy import deepcopy
from itertools import product
import unittest

import check_visible_changes as audit
import visible_changes as c105


class TestVisibleChanges(unittest.TestCase):
    def test_all_gates_and_candidate_signs(self):
        # A witness makes the gate sensitive at that exact partner pattern for either slot.
        for lower,partner,g in product(audit.TABLES,repeat=3):
            for side in (0,1):
                def result(a,b):
                    x = lower[a]+partner[b]
                    return g[int(x if not side else x[::-1],2)]
                learner = c105.Sender('Visible',0,None)
                a = 0
                for b in range(4):
                    for k in (1,3,2,0,1,3,2,0):
                        changed = int(result(k,b)!=result(a,b))
                        choice = learner.observe(k,changed,b)
                        if choice!='.':
                            self.assertEqual(lower[a]!=lower[k],bool(changed))
                        a = k
                stats = c105.assess_sender(learner.snapshot(),lower)
                self.assertEqual((stats['unique'],stats['right'],stats['false']),(1,1,0))

    def test_witness_is_specific(self):
        sender = c105.Sender('Visible',0,None)
        self.assertEqual(sender.observe(1,0,0),'.')
        self.assertEqual(sender.observe(3,1,2),'+')
        self.assertEqual(sender.observe(2,0,0),'.')
        self.assertEqual(sender.observe(0,0,2),'0')
        self.assertEqual(sender.snapshot()['silence'],[0,1,0,0])
        self.assertEqual(sender.mask,4)

    def test_masked_flip_is_harmful_under_all(self):
        # Lower 0001. Upper AND hides 01 to 11 with partner zero.
        for name,bad in [('All',1),('Visible',0),('Flips',0)]:
            sender = c105.Sender(name,1,None)
            sender.observe(3,0,0)
            self.assertEqual(c105.assess_sender(sender.snapshot(),'0001')['false'],bad)

    def test_inconsistent_tie_is_not_unique(self):
        sender = c105.Sender('All',1,None)
        sender.observe(3,1,0)
        sender.observe(1,0,0)
        stats = c105.assess_sender(sender.snapshot(),'0001')
        self.assertEqual([stats[k] for k in ('viable','unique','tied')],[0,0,1])

    def test_positive_changes_cannot_eliminate_xor(self):
        for method,unique in [('Known',1),('Flips',0)]:
            sender = c105.Sender(method,0,None)
            for nxt,flip in [(1,1),(3,0),(2,0),(0,1)]:
                sender.observe(nxt,flip,0)
            view = sender.snapshot()
            self.assertEqual(c105.assess_sender(view,'0111')['unique'],unique)
            if method=='Flips':
                self.assertEqual(view['table'],'0110')

    def test_counts_draw_matches_volume_and_batch_restore(self):
        for method in c105.SETS['Draw']:
            s = c105.Sender(method,0,'draw-11-1-'+method[-1])
            control = c105.Sender('Visible',0,None)
            timeline = []
            for t,(a,b) in enumerate([(0,1),(1,3),(3,2),(2,0)]*15,2):
                ctx = t%3
                flip = int(ctx==1 and 3 in (a,b))
                timeline.append([t,a,b,ctx,flip,0])
                control.observe(b,flip,ctx)
                s.observe(b,flip,ctx)
                before = deepcopy(vars(s))
                self.assertEqual(sum(control.snapshot()['silence']),sum(s.snapshot()['silence']))
                self.assertEqual(before,vars(s))
            self.assertGreater(sum(s.pool),s.quota)
            self.assertGreater(s.quota,0)
            self.assertEqual(audit.reconstruct('11',1,method,0,timeline)[1]['64'],s.snapshot())

    def test_feedback_single_use(self):
        rows,wires,secret = c105.problem(105999,None)
        stream = c105.practice(rows[:1],wires,secret)
        _,callback = next(stream)
        reply = callback([1]*8)
        self.assertEqual(reply,c105.truth(rows[0],wires,secret)[1])
        with self.assertRaises(AssertionError):
            callback([0]*8)
        stream = c105.practice(rows[:1],wires,secret)
        next(stream)
        with self.assertRaises(AssertionError):
            next(stream)

    def test_ambiguity_from_raw_inputs(self):
        self.assertEqual(c105.projected({(0,0):1}),list(c105.RULES))
        for f in c105.RULES:
            seen = {(a,b):int(f[a]=='1' and b==1) for a,b in product(range(4),repeat=2)}
            self.assertEqual(c105.projected(seen),[f])
        self.assertEqual(list(map(len,c105.c90.solutions('1'+'0'*15))),[1,1,1])

    def test_rebuild_and_audit_changes(self):
        seed,row,stream,_ = c105.run_layout((105999,None))
        self.assertEqual(audit.audit_layout((seed,None,row,stream)),seed)
        self.assertEqual(len(row['stats']),12)
        for m in c105.ARMS:
            reports = stream['records'][m]
            self.assertEqual(len(reports['reports']),1024)
            if m!='Direct':
                self.assertEqual(set(reports['guesses'][:512]),{'00000000'})
        w = row['wires']
        facts = audit.answers(w,row['secret'],stream['stream'])
        tampered = deepcopy(row['stats']['Visible'])
        tampered['readers'][0]['votes'][0] += 1
        with self.assertRaises(AssertionError):
            audit.audit_fit(seed,'Visible',stream['stream'],w,row['secret'],row['ref'],facts,
                            stream['records']['Visible'],tampered)
        for k in ('signals','decisions','packets','probes','guesses'):
            logs = deepcopy(stream['records']['Visible'])
            if k=='probes':
                logs[k]='invalid'
            else:
                logs[k][0]=None
            with self.assertRaises(AssertionError):
                audit.audit_fit(seed,'Visible',stream['stream'],w,row['secret'],row['ref'],facts,logs,
                                row['stats']['Visible'])

    def test_decisions_require_all_strict_margins(self):
        def fit(a,b,c):
            return dict(lower={'512':dict(right=a)},upper={'1024':dict(solved=b,errors=c)})
        trial = dict(stats=dict(Visible=fit(7,6,0),All=fit(6,5,1),Direct=fit(8,5,1)))
        self.assertTrue(c105.contrast([trial,trial],['All'])['stable'])
        self.assertTrue(c105.contrast([trial],['Direct'])['win'])
        self.assertFalse(c105.contrast([trial],['All'])['stable'])
        trial['stats']['All']=fit(7,5,1)
        self.assertFalse(c105.contrast([trial],['All'])['win'])


if __name__=='__main__':
    unittest.main()

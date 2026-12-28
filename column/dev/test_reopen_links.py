"""C68 timing, resets and controls tested with synthetic Boolean rows."""
import unittest

import check_reopen_links as audit
import reopen_links as r


def examples():
    rows = []
    for t in range(640):
        x = [(t>>k)%2 for k in range(8)] + [t%2,0,1,t%3==0]*4
        rows.append((list(map(int,x)),[x[j]^x[(j+1)%8] for j in range(8)]))
    return rows


class Revision(unittest.TestCase):
    def test_survivors_keep_training_evicted_pairs_restart(self):
        net = r.Revisable()
        net.reopen([0,1,2,3])
        stay, leave = r.base.INDEX[(0,1)],r.base.INDEX[(1,2)]
        for idx in (stay,leave):
            cell = net.cells[idx]
            for _ in range(8):
                cell.teach(0,1)
            net.keys[idx] = net.priority(cell)
        kept,removed = net.cells[stay],net.cells[leave]
        net.reopen([0,1,4,5])
        self.assertNotIn(leave,net.cells)
        self.assertNotIn(leave,net.keys)
        self.assertEqual(net.lead,stay)
        net.reopen([0,1,2,5])
        self.assertIs(net.cells[stay],kept)
        self.assertIsNot(net.cells[leave],removed)
        self.assertEqual(net.cells[stay].seen,8)
        self.assertEqual(net.cells[leave].seen,0)
        self.assertEqual(net.cells[leave].balance,0)
        self.assertEqual(net.cells[leave].entries(),'....')
        self.assertEqual(len(net.keys),6)
        self.assertEqual(list(net.cells),sorted(net.cells))

    def test_feedback_and_canonical_order(self):
        net = r.Revisable()
        net.reopen([7,8,9,10])
        net.reopen([0,7,8,9])
        answer,record = net.predict([0]*24,2)
        self.assertEqual(record[0],[r.base.INDEX[(0,7)],r.base.INDEX[(0,8)]])
        with self.assertRaises(AssertionError):
            net.reopen([0,1,2,3])
        net.feedback(answer==1)
        self.assertEqual(net.cells[record[0][1]].entries(),'1...')

    def test_cumulative_access_can_only_change_after_feedback(self):
        rows = examples()
        original,_ = r.train('Cumulative',rows)
        window,_ = r.train('Window',rows)
        self.assertEqual(original['stages']['128'],window['stages']['128'])
        self.assertEqual(original['budget'],dict(counts=98304,sorts=32,peak=276,calls=10240))
        x,y = rows[256]
        rows[256] = x,[1-v for v in y]
        changed,_ = r.train('Cumulative',rows)
        self.assertEqual(original['stages']['256'],changed['stages']['256'])
        for a,b in zip(original['trace'],changed['trace'],strict=True):
            self.assertEqual(a[:257],b[:257])
        self.assertNotEqual(original['stages']['384']['scores'],changed['stages']['384']['scores'])
        self.assertNotEqual(original['stages']['256']['scores'],window['stages']['256']['scores'])

    def test_permanent_c66_overlap_and_reconstruction(self):
        rows = examples()
        bank,_ = r.train('Permanent',rows)
        old = r.four.train('Adjusted',{},rows,False)
        self.assertEqual(bank['trace'],old['trace'])
        self.assertEqual(bank['end']['leaders'],old['snapshots']['640'])
        events = [x+y for x,y in rows]
        audit.reconstruct(bank,events,0,'Permanent')
        bank['stages']['256']['after']['digests'][0] = 'bad'
        with self.assertRaises(AssertionError):
            audit.reconstruct(bank,events,0,'Permanent')

    def test_strict_subset_and_losses(self):
        first = [(1,0),(0,0),(0,1),(1,0)]
        other = [(0,0),(1,0),(1,0),(1,1)]
        stats = r.compare(dict(late=first,final=first),dict(late=other,final=other))
        self.assertEqual(stats['final'],dict(n=4,current=2,other=3,saved=2,lost=1))
        self.assertEqual(stats['strict'],dict(n=2,current=1,other=1,saved=1,lost=1))


if __name__=='__main__':
    unittest.main()

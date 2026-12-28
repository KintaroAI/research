"""C82 synthetic checks of abstention, donor isolation, replay and costs."""
from itertools import product
import unittest

import ambiguous_feedback as p
import check_ambiguous_feedback as audit
from test_reader_feedback import fixture


def synthetic(task):
    states,item,rows,_ = fixture()
    spec = dict(changes=[0,p.GAPS[task]],after=1)
    pairs = [sorted((j,(j+1)%8)) for j in p.N]
    pairs[0],pairs[spec['changes'][1]] = [0,8],[spec['changes'][1],9]
    spec['pairs'] = pairs
    data = []
    for i,(x,z,_,_) in enumerate(rows):
        if i in (1,2,3):
            x = [0]*24
            x[8],x[9] = int(i!=3),int(i!=2)
        y = [x[a]^x[b] for a,b in pairs]
        data.append((x,z,y,p.old.relations(y,2)))
    return states,item,data,spec


class Abstention(unittest.TestCase):
    def test_every_error_pattern_with_permuted_readers(self):
        states,item,_,_ = fixture()
        order = [7,3,4,2,5,0,6,1]
        wires = p.wiring([states[8+i] for i in order],item['mapping'])
        for mask in product((0,1),repeat=8):
            misses = p.old.relations(mask,2)
            reports = [misses[h] for h in order]
            eligible,marked = audit.reports({k for k in p.N if misses[k]})
            for j,(a,b,c,d) in enumerate(wires):
                self.assertEqual(eligible[j],p.compatible(reports[a],reports[b],reports[c],reports[d]))
                self.assertEqual(marked[j],reports[a]&reports[b])
                if sum(mask)<=2 and eligible[j]:
                    self.assertEqual(bool(mask[j]),marked[j])

    def test_abstaining_pays_for_checks_but_does_not_teach(self):
        q = p.Sender([0,'0110',False,0],[0,1,2,3],'Relay')
        x = [0]*24
        q.observe(1,x,0,1,0,None,None)
        self.assertIsNone(q.learner)
        q.observe(2,x,0,1,1,None,None)
        start = q.learner.bank.digest()
        for t in range(3,20):
            guess = q.predict(x)
            q.observe(t,x,guess,1,0,None,None)
            self.assertEqual(q.learner.bank.digest(),start)
        self.assertEqual(q.learner.sorter.bins,p.base.Sorter().bins)
        guess = q.predict(x)
        q.observe(20,x,guess,1,1,None,None)
        self.assertNotEqual(q.learner.bank.digest(),start)
        self.assertEqual(q.finish()['targets'],'.'*17+'1')

    def test_opposite_errors_and_donor_tampering(self):
        states,item,rows,spec = synthetic('Opposite')
        masks = [[dict(wake=42,targets='0.'*512) for _ in p.N]]
        records,stats = {},{}
        for arm in p.ARMS:
            callback = (lambda k:p.retrieve(masks,k)) if arm=='Yoked' else None
            rec,_ = p.train(arm,states,item['mapping'],item['initial'],p.c81.live(rows,arm=='Direct'),callback)
            records[arm] = rec
            measured = p.assess(rec,spec,rows,states,item['mapping'])
            checked = audit.inspect(rows,spec,states,item,rec,arm,masks)
            self.assertEqual(measured,checked)
            stats[arm] = measured
        self.assertEqual(records['Readers']['flags'][1],'10101010')
        self.assertEqual(records['Relay']['allowed'][1],'01010101')
        self.assertEqual([i for i,v in enumerate(stats['Relay']['cells']) if v['wake']],[0,4])
        self.assertEqual(stats['Relay']['cells'][0]['wake'],3)
        self.assertEqual(stats['Yoked']['costs']['updates'],1024)
        self.assertEqual(stats['Readers']['costs']['updates'],4096)
        self.assertEqual(stats['Relay']['costs']['attempts'],2048)
        masks[0][0]['targets'] = '.0'*512
        with self.assertRaises(AssertionError):
            audit.inspect(rows,spec,states,item,records['Yoked'],'Yoked',masks)
        records['Relay']['logs'][0]['blocks'][0]['digest'] = 'bad'
        with self.assertRaises(AssertionError):
            audit.inspect(rows,spec,states,item,records['Relay'],'Relay',masks)

    def test_adjacent_hidden_mistakes_and_across_equivalence(self):
        for task in ('Adjacent','Across'):
            states,item,rows,spec = synthetic(task)
            reports = []
            for arm in ('Relay','Readers','Direct'):
                rec,_ = p.train(arm,states,item['mapping'],item['initial'],p.c81.live(rows,arm=='Direct'))
                reports.append(rec)
            if task=='Adjacent':
                self.assertEqual(reports[0]['flags'][1],'00000000')
                self.assertEqual(reports[0]['allowed'][1],'01010101')
                self.assertEqual(reports[1]['allowed'][1],'11111111')
            else:
                self.assertEqual(reports[0]['logs'],reports[1]['logs'])
                self.assertEqual(reports[0]['logs'],reports[2]['logs'])
                self.assertTrue(all(x=='11111111' for x in reports[0]['allowed']))

    def test_empty_fresh_block(self):
        data = {str(i):dict(cases={}) for group in p.GROUPS.values() for i in group}
        self.assertEqual(p.decide(data),audit.decisions(data))


if __name__=='__main__':
    unittest.main()

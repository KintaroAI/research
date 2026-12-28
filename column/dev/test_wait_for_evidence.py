"""Synthetic evidence, including a 300-step interval without any informative flip."""
import unittest
from copy import deepcopy

import wait_for_evidence as study
import check_wait_for_evidence as audit
from test_ready_pairs import example
from wait_for_evidence import c86,c90,c101


class Extend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec,raw,cls.rows,y=example()
        cls.clock=audit.c93.events(raw,y)[1]
        cls.cut=cls.clock['cut']
        cls.design=c90.reference(cls.spec)

    def delayed(self,n):
        start=self.rows[self.cut-1]
        extra=[start[:-1]+(start[-1]^((j+1)%2),) for j in range(n)]
        return self.rows[:self.cut]+extra+self.rows[self.cut:1024-n]+self.rows[1024:]

    def fit(self,rows,name,source=None):
        return study.fit_arm('toy',self.spec,rows,self.design,name,source)

    def checked(self,rows,name,source=None):
        score,trace,_=self.fit(rows,name,source)
        raw=list(map(c86.bits,rows))
        y=[c86.bits(c90.targets(row,self.spec)[1]) for row in rows]
        hits,timing=audit.c93.events(raw,y)
        deadlines={} if source is None else {name:c101.rotation(source['net'],source['schedule'],int(name[-1]))}
        audit.inspect_arm('toy',raw,y,name,timing,hits,deadlines,trace,score,self.design)
        return score,trace

    def test_no_extension(self):
        wait,w=self.checked(self.rows,'Wait')
        unique,u,_=self.fit(self.rows,'Unique')
        self.assertEqual(study.changes(wait,unique,w,u),[])
        self.assertEqual(wait['net'],unique['net'])
        self.assertEqual(w,u)

    def test_original_forces_only_ties(self):
        rows=self.delayed(300)
        wait,w=self.checked(rows,'Wait')
        unique,u,_=self.fit(rows,'Unique')
        changes=study.changes(wait,unique,w,u)
        self.assertEqual(len(changes),8)
        self.assertTrue(all(row['extra']>44 and not row['unresolved'] for row in changes))
        self.assertEqual(wait['lower']['identified'],8)
        self.assertTrue(all(x>=self.cut+302 for x in wait['schedule']['starts']))
        self.assertEqual(wait['costs']['teacher_bits']-unique['costs']['teacher_bits'],
                         sum(row['extra'] for row in changes))

    def test_no_lesson_replay(self):
        old,_,_=self.fit(self.rows,'Wait')
        new,_,_=self.fit(self.delayed(300),'Wait')
        for name in ('starts','stops'):
            self.assertEqual([x+300 for x in old['schedule'][name]],new['schedule'][name])
        self.assertEqual(old['net']['rules'],new['net']['rules'])
        self.assertEqual(old['costs']['reader_reads']-new['costs']['reader_reads'],2400)

    def test_never_decided(self):
        rows=self.delayed(1024-self.cut)
        for arm in ('Wait','Together'):
            s,t=self.checked(rows,arm)
            self.assertEqual(s['schedule']['unresolved'],list(range(8)))
            self.assertTrue(all(rule['table']=='0000' for rule in s['net']['rules']))
            self.assertEqual(t['signals'],['']*8)
            self.assertEqual(s['costs']['release_bits'],0)
            self.assertEqual(s['costs']['reader_reads'],0)
            self.assertEqual(s['checkpoints'][-1]['exact'],0)

    def test_matched_move(self):
        rows=self.delayed(300)
        baseline,records=self.checked(rows,'Wait')
        barrier,b=self.checked(rows,'Together')
        self.assertEqual(records['signals'],b['signals'])
        self.assertLessEqual(barrier['costs']['reader_reads'],baseline['costs']['reader_reads'])
        for name in ('Move1','Move4'):
            shifted,_=self.checked(rows,name,baseline)
            self.assertCountEqual(shifted['schedule']['starts'],baseline['schedule']['starts'])
            self.assertCountEqual(shifted['schedule']['stops'],baseline['schedule']['stops'])
            self.assertEqual(shifted['costs']['schedule_bits'],80)

    def test_detect_changed_reports(self):
        wait,trace=self.checked(self.rows,'Wait')
        unique,rec,_=self.fit(self.rows,'Unique')
        damaged=deepcopy(trace)
        damaged['reports'][0]='00000000' if rec['reports'][0]!='00000000' else '11111111'
        with self.assertRaises(AssertionError):
            study.changes(wait,unique,damaged,rec)

    def test_layout_dependence(self):
        def case(d,e):
            return dict(stats={'Wait':{'checkpoints':[dict(exact=4+d,errors=8-e)]},
                               'Local':{'checkpoints':[dict(exact=4,errors=8)]}})
        table=study.contrast([case(1,8),case(0,0)],'Local',0)
        self.assertTrue(table['wins'])
        self.assertFalse(table['leave_one_out'])
        self.assertTrue(study.contrast([case(1,8),case(1,1)],'Local',0)['leave_one_out'])


if __name__=='__main__':
    unittest.main()

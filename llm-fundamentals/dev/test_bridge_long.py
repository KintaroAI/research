import unittest

import bridge_long as br


def rec(n):
    return dict(measure=dict(both=n,median=n/20),report=dict(bpb=.7),
                scores=[[[1,0],[0,1]] if i<n else [[1,0],[1,0]] for i in range(128)])


def fixture():
    return dict(Dense=dict(intact=rec(100),seconds=1500),Key=dict(intact=rec(15)),
                Narrow=dict(intact=rec(17)),Bridge=dict(intact=rec(80),seconds=1200,
                erased=rec(81),scope=dict(narrow=rec(18))))


class Long(unittest.TestCase):
    def test_aperture(self):
        row=br.judge(fixture())
        self.assertEqual(row['decision'],'success')
        self.assertFalse(row['remote'])
        self.assertEqual(row['speed'],1.25)
        self.assertGreater(row['gains']['narrow']['ci'][0],0.)

    def test_controls(self):
        for case in ['narrow','ablation','fast','loss','recall']:
            r=fixture()
            if case=='narrow':
                r['Narrow']['intact']=rec(80)
            elif case=='ablation':
                r['Bridge']['scope']['narrow']=rec(80)
            elif case=='fast':
                r['Bridge']['seconds']=1201
            elif case=='loss':
                r['Bridge']['intact']['report']['bpb']=.700001
            else:
                r['Bridge']['intact']=rec(79)
            self.assertFalse(br.judge(r)['gates'][case])
            self.assertEqual(br.judge(r)['decision'],'negative')

    def test_old_strict_wins_are_not_count_only(self):
        item=fixture()
        item['Bridge']['scope']['narrow']=rec(74)
        item['Bridge']['scope']['narrow']['scores'].reverse()
        self.assertLess(br.judge(item)['gains']['ablation']['ci'][0],0.)


if __name__=='__main__':
    unittest.main()

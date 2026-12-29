import unittest

from check_channel_groups import audit, compare, signed_fit, verdict


def fixture():
    wide, compact, fits = {}, {}, {}
    for seed in (1461, 1462):
        for group, results in [(wide, dict(Dense=.8, Cycle=.94, Butterfly=.92)),
                               (compact, dict(Dense512=.90)), (fits, dict(Cycle256=.86, Layer256=.84))]:
            for arm, score in results.items():
                group[f'{arm}-{seed}'] = dict(report=dict(bpb=score), status='complete',
                                             step=20000, targets=40960000, rates='rate', seconds=200.,
                                             draws=seed, initial='a', parameters=12863488)
    return wide, compact, fits


class Tests(unittest.TestCase):
    def test_record_reaches_original_report_reader(self):
        row = dict(seed=1461, width=1024, arm='Cycle256', step=0, history=[],
                   initial='start', checkpoint='end', meter='trace', draws='rows',
                   rates='rates', parameters=12863488, status='nonfinite')
        verified = signed_fit(row, 'record', dict(bad_meter=True, report=None, validation=None))
        fit = audit.checked_fit(row, verified, 'record', True)
        self.assertEqual(fit['initial'], 'start')
        verified['initial'] = 'other'
        with self.assertRaises(AssertionError):
            audit.checked_fit(row, verified, 'record', True)

    def test_native(self):
        result = compare(1024, *fixture())
        self.assertEqual(result['half'], 'pass')
        self.assertEqual(result['layer'], 'pass')
        self.assertEqual(result['within'], 'fail')
        self.assertAlmostEqual(result['matches'][0]['fraction_recovered'], 4/7)

    def test_short(self):
        a, b, c = fixture()
        del c['Layer256-1462']
        self.assertEqual(compare(1024, a, b, c)['half'], 'descriptive')
        self.assertEqual(verdict([False, None]), 'descriptive')
        self.assertEqual(verdict([False, True]), 'inconclusive')

    def test_reject_unequal(self):
        for key in ('initial', 'draws', 'parameters', 'rates', 'step', 'targets'):
            a, b, c = fixture()
            c['Layer256-1462'][key] = 'wrong'
            with self.assertRaises(AssertionError):
                compare(1024, a, b, c)

    def test_split_and_invalid_baseline(self):
        a, b, c = fixture()
        c['Cycle256-1462']['report']['bpb'] = .90
        self.assertEqual(compare(1024, a, b, c)['half'], 'inconclusive')
        a['Cycle-1462']['report']['bpb'] = .8
        self.assertEqual(compare(1024, a, b, c)['half'], 'descriptive')


if __name__ == '__main__':
    unittest.main()

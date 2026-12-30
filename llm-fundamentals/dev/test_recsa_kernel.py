import unittest
from recsa_bench import verdict,play,counts


def outcomes():
    def time(fused):
        return {str(t):{k:{'ms':v} for k,v in dict(Fused=fused,Reference=2.,Dense=1.1).items()}
                for t in (1024,32768)}
    yes,no = time(1.),time(1.1)
    assert verdict(True,yes,yes)==('success','success')
    assert verdict(True,no,no)==('negative','negative')
    assert verdict(True,yes,no)==('inconclusive','inconclusive')
    assert verdict(False,yes,yes)==('negative','negative')
    assert verdict(False,no,no)==('negative','negative')
    assert verdict(False,yes,no)==('negative','negative')


def timer():
    seen = []
    def measure(f):
        assert len(seen)>=15
        for _ in range(3):
            f()
        return (1.,1)
    tasks = {name:(lambda s=name:seen.append(s)) for name in 'abc'}
    for reverse in (False,True):
        seen.clear()
        log = play(tasks,reverse,measure)
        assert all(len(v)==12 for v in log.values())
        assert ''.join(seen[:15])=='aaaaabbbbbccccc'
        want = ('aaabbbccc','cccbbbaaa')
        assert ''.join(seen[15:])==''.join(want[(i+reverse)%2] for i in range(12))


class Kernel(unittest.TestCase):
    def test_timer(self):
        timer()

    def test_outcomes(self):
        outcomes()

    def test_counts(self):
        self.assertEqual(counts(64)['entries'],64)
        self.assertEqual(counts(1024)['valid'],113.75)
        self.assertEqual(counts(1024)['last'],144)
        self.assertEqual(counts(1024)['entries'],128)
        self.assertEqual(counts(32768)['last'],256)


if __name__=='__main__':
    unittest.main()

import unittest
import recsa_local as local


def boundaries():
    def test(n=360,g=.022,lo=.015,extra=.02,l=.01):
        return local.decision(dict(wins=n,bands=[100,90,n-190]),dict(wins=377),
                              (g,lo,.04),(extra,l,.03))
    assert test()=='success'
    assert test(n=358)=='negative'
    assert test(g=.019)=='negative'
    assert test(lo=-.003)=='inconclusive'
    assert test(extra=0)=='negative'
    assert test(l=0)=='inconclusive'


class Reservations(unittest.TestCase):
    def test_decisions(self):
        boundaries()

    def test_routes(self):
        local.select.check('cpu')


if __name__=='__main__':
    unittest.main()

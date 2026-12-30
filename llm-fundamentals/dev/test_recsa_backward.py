"""F433. Exercise outcome boundaries."""
from recsa_backward import judge,decide


def cases():
    ref = dict(wins=100,bits=1.,validation=[1.],seconds=2.,peak=1000)
    def one(**kw):
        return judge(dict(dict(ref,seconds=1.,peak=700),**kw),ref)
    assert one(wins=95)['passed'] and not one(wins=94)['fidelity']
    assert not one(bits=1.021)['passed'] and not one(validation=[.949])['fidelity']
    assert not one(seconds=1.01)['passed'] and not one(peak=701)['passed']
    assert decide([one(),one()])=='success'
    assert decide([one(),one(peak=701)])=='inconclusive'
    assert decide([one(wins=106)])=='negative'


if __name__=='__main__':
    cases()
    print('Joint speed and quality criteria pass the boundary tests.')

"""F429 boundary and counter tests."""
from recsa_scale import decision, LENGTHS, summary, sweep


def cases():
    anchor = dict(Dense=11.,Fused=10.)
    def run(ratios):
        return summary({str(n):dict(Dense=[(r*10,1)]*8,Fused=[(10.,1)]*8)
                        for n,r in zip(LENGTHS,ratios)})
    a,b,c,d = [run(r) for r in [(1.,1.2,1.1,1.2),(1.,1.,1.2,1.3),(1.,1.,1.,1.2),(1.6,2.,3.,5.)]]
    assert decision(anchor,[a,b])==('success',131072)
    assert decision(anchor,[a,a])==('success',65536)
    assert decision(anchor,[a,c])==('inconclusive',262144)
    assert decision(anchor,[b,d])==('inconclusive',None)
    assert decision(anchor,[c,c])==('negative',262144)
    for reverse in (False,True):
        log = []
        def measure(op,repeats):
            assert repeats==1
            log.append('!')
            op()
            return (1,1)
        result = sweep(dict(a=lambda:log.append('a'), b=lambda:log.append('b')),reverse,measure)
        assert ''.join(log)=='aaabbb'+('!b!a!a!b' if reverse else '!a!b!b!a')*4
        assert len(result['a'])==len(result['b'])==8


if __name__=='__main__':
    cases()
    print('F429 decision boundary and event ordering agree.')

"""F534. CPU checks of role screens, occurrence rules, masks and utility."""
import numpy as np
import recsa_wordbank as bank
import recsa_wordsearch as search
import recsa_wordpanel as panel
import recsa_wordmetrics as metrics
from recsa_wordread import costs,qualify


def test_role():
    lex = dict(words=np.array(['rain','asked','kind']),types=[0,1,2],held=[True]*3)
    ids = {'rain':0,'asked':1,'kind':2}
    def take(text):
        return [i for i,_ in panel.occurrences(text,panel.pattern(lex),ids,lex)]
    assert take('The rain fell. He asked for a kind friend.')==[0,1,2]
    assert take('She was kind of nice.')==[]
    assert take('He never asked him.')==[]
    assert take("No rainfall in a rainy season.")==[]


def test_cost():
    assert metrics.fixtures()==6
    z = dict(logits=np.zeros((3,10000)),Age4_idx=np.arange(3))
    np.testing.assert_allclose(costs(z,np.arange(3))['Age4']['bits'],np.log2(10000))
    x = {k:dict(bits=np.full(96,v)) for k,v in [('Age4',4.),('Wrong',4.),('TrueGroup',3.8)]}
    assert qualify(x)[1]
    x['TrueGroup']['bits'][:32] = 4.1
    assert not qualify(x)[1]


def test_lexical():
    rng = np.random.default_rng(5341)
    x = rng.integers(12,size=(512,48))
    q = rng.integers(12,size=(5,32))
    w = search.frequency(x)
    search.lexical_check(dict(key=x,query=q,borders=np.arange(6)*100),w)
    assert w[bank.MASK]==0


if __name__=='__main__':
    test_role()
    test_cost()
    test_lexical()
    print('F534 unit tests passed')

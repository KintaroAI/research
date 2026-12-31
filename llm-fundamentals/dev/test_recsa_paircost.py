"""F583. Exact timing decisions and fixed stratified sample."""
import numpy as np

from recsa_paircost_index import compile_module
from recsa_paircost_time import summary,classify,ARMS
from recsa_paircost_data import samples


def tests():
    chosen = samples()
    assert chosen.shape==(2,64)
    for x in chosen:
        assert len(np.unique(x))==64 and (x<3072).sum()==32 and max(x)<6144
    control = dict(Sample=1.10,Mix=1.10,Original=.98,Wide=.95)
    expected = classify(control)
    assert expected['decision']==expected['speed']=='success'
    for k in ('Sample','Mix','Wide','Original'):
        changed = classify({**control,k:control[k]+.001})
        assert changed['speed' if k=='Original' else 'decision']=='negative'
    price = dict(Half=1.,Sample=1.,Mix=1.,Original=1.1,Recent=.1,Wide=1.5)
    data = {k:[dict(seconds=[v]*6+[6*v])]*2 for k,v in price.items()}
    verdict = summary(dict(rounds=[dict(methods=data)]*12))
    assert verdict['decision']==verdict['speed']=='success'
    assert set(verdict['times'])==set(ARMS)
    assert np.isclose(verdict['times']['Half']['ratios']['Recent'],10)


if __name__=='__main__':
    assert __debug__
    tests()
    compile_module()
    print('Native compilation, stratification and timing rules passed')

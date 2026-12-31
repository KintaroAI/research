"""F514. Reuse the literal phase and prior control. Check new thresholds."""
import numpy as np
from test_recsa_fixedage import fixtures as phases
from recsa_confirmage import interval,decision


def fixtures():
    phases()
    good = [30,1,52]
    assert decision(good,good,[1,1,2],191,238)=='success'
    assert decision(good,good,[0,0,2],191,238)=='negative'
    assert decision(good,good,[1,0,2],191,238)=='inconclusive'
    assert decision(good,good,good,190,238)=='negative'
    assert decision(good,[29,1,52],good,191,238)=='negative'
    assert interval(np.ones(384,dtype=int))==[384]*3


if __name__=='__main__':
    fixtures()
    print('Placement, prior and confirmation criteria passed')

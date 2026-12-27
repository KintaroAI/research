import unittest
import numpy as np
import route_and_order as ro


class Pair(unittest.TestCase):
    def test_unchanged(self):
        data=dict(S='old',G='new')
        orders=list(range(8))
        self.assertEqual(ro.paired(data,'SG',orders),(data,orders))
        reverse,swapped=ro.paired(data,'GS',orders)
        self.assertEqual(reverse,dict(S='new',G='old'))
        self.assertEqual(swapped,[4,5,6,7,0,1,2,3])
        self.assertEqual(ro.paired(reverse,'GS',swapped),(data,orders))

    def test_routes(self):
        a,b=ro.table(2742),ro.table(31702)
        np.testing.assert_array_equal(ro.sn.dispatch(),a)
        np.testing.assert_array_equal(np.bincount(a),np.bincount(b))
        self.assertFalse(np.array_equal(a,b))

    def test_score_direction(self):
        def item(first,new,old):
            return dict(complete=True,checks=dict(S4=dict(S=first),G4=dict(G=new,S=old)),
                        usage=dict(S=dict(used=1,top_one_percent=1),G=dict(used=1,top_one_percent=1),overlap=1),
                        damage=old-first,age=dict(G4=dict(total=1)))
        a,b=item(2,3,4),item(2,3,3.5)
        r=ro.compare_cells(2742,'GS',{'200':a,'20000':b},a['checks'])
        self.assertTrue(r['decision']['passed'])
        self.assertEqual(r['models']['20000']['damage'],1.5)

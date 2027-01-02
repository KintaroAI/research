"""Small synthetic CAPG files, no model, graph library or real data."""
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if __package__:
    from .edge_geometry import degrees, group, summary
else:
    from edge_geometry import degrees, group, summary


def fixture(n, base, upper=None, total=None):
    upper = upper or {}
    arcs = sum(len(v) for links in (base,upper) for v in links.values())
    buf = bytearray(struct.pack("<6IQ",0x47504143,1,n,624,1+bool(upper),
                                min(upper,default=0),arcs if total is None else total))
    for i in range(n):
        buf.extend(struct.pack("<f3068xI",1.,i in upper))
        for layer in ([base,upper] if i in upper else [base]):
            buf.extend(struct.pack("<I",len(layer.get(i,()))))
            for j in layer.get(i,()):
                buf.extend(struct.pack("<If",j,0.))
    return buf


class TestGeometry(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"snapshot.bin"

    def test_directed(self):
        # Three reciprocal pairs, three one-way arcs, no explicit chain.
        base = {0:[2,4],1:[4],2:[0,5],3:[0],4:[1],5:[0,2]}
        self.path.write_bytes(fixture(8,base))
        counts,fraction = degrees(self.path)
        np.testing.assert_array_equal(counts,[[3,2],[1,1],[2,2],[0,1],[2,1],[1,2],[0,0],[0,0]])
        self.assertEqual(fraction,6/9)
        selected = group(counts,[0,3,0])
        self.assertAlmostEqual(selected.pop("p10_in"),.6)
        self.assertEqual(selected,dict(n=3,zero_in=1,mean_in=2.,mean_out=5/3,median_in=3.))
        audit = summary(self.path)
        self.assertEqual(audit["arcs"],9)
        self.assertEqual([q["zero_in"] for q in audit["quartiles"]],[0,1,0,2])
        self.assertEqual(audit["quartiles"][0]["reciprocal_fraction"],2/3)
        self.assertEqual(group(counts,[])["n"],0)
        with self.assertRaises(ValueError):
            group(counts,[-1])

    def test_upper_and_block_boundary(self):
        self.path.write_bytes(fixture(514,{0:[513],513:[0],127:[513]},{31:[32],32:[31]}))
        counts,fraction = degrees(self.path)
        self.assertEqual(fraction,2/3)
        self.assertEqual(counts[-1].tolist(),[2,1])
        self.assertEqual(counts[31:33].sum(),0)
        self.assertEqual(counts.sum(),6)
        self.path.write_bytes(fixture(1,{}))
        self.assertEqual(degrees(self.path)[1],0.)

    def test_invalid(self):
        tiny = fixture(3,{0:[2]})
        for raw in (tiny[:-1],tiny+b"X",fixture(3,{0:[2]},total=9),fixture(3,{0:[0]}),
                    fixture(3,{0:[3]}),fixture(3,{0:[1]}),fixture(3,{0:[2,2]}),
                    fixture(33,{0:list(range(2,33))}),fixture(32,{}, {31:[25]})):
            self.path.write_bytes(raw)
            with self.assertRaises(ValueError):
                degrees(self.path)


if __name__=="__main__":
    unittest.main()

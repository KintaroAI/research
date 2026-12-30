"""F282 synthetic fixtures only. No text, checkpoints or fitting."""
import unittest

import numpy as np

import audit282 as audit
import repair_wire as codec
from subword_repair import accounting,index


def rejected(blob,bank):
    try:
        codec.decode(blob,bank)
    except (AssertionError,KeyError,ValueError):
        return
    raise AssertionError('invalid record accepted')


def simulate(ids,kind,roots=None,pred=None,counts=None):
    n = len(ids)
    rid = int(roots is not None)
    bank = {rid:index(roots,pred)} if rid else {}
    width = roots.shape[1] if rid else 0
    book,codes = (b'',None) if counts is None else audit.reference(counts)
    if counts is not None:
        assert codec.lengths(counts)==book
    data = codec.encode(ids,kind,rid,roots,pred,book)
    np.testing.assert_array_equal(codec.decode(data,bank),ids)
    y,parts = audit.parse(data,kind,rid,n,width,roots,pred,book,codes)
    np.testing.assert_array_equal(y,ids)
    lengths = np.frombuffer(book,dtype='u1')[ids] if book else None
    errors = np.count_nonzero(ids!=pred,axis=1) if rid else None
    a = accounting(kind,n,width,errors,lengths=lengths)
    assert a['total']==len(data)
    for k,v in parts.items():
        assert a[k]==v
    return data


def fixtures():
    ids = np.array([[0]*64,[9999]*64,[0,9999]*32],dtype='<u2')
    pred = ids.copy()
    pred[1,-1] -= 1
    pred[2] = 42
    roots = np.arange(3*102,dtype='u1').reshape(3,102)
    bank = {1:index(roots,pred)}
    # An artificial 102-byte root makes the one-error row tie at 112 bytes.
    patch = simulate(ids,4,roots,pred)
    switch = simulate(ids,5,roots,pred)
    assert len(patch)==16+16+110+112+222
    assert switch[16]==0b01100000 and len(switch)==16+1+16+110+112+112
    assert len(simulate(ids,1))==16+3*112
    assert len(simulate(ids,2))==16+3*107
    assert codec.lengths([1]*4)==bytes([2]*4)
    assert codec.canonical(bytes([2]*4))==[(i,2) for i in range(4)]
    counts = [987]+[0]*9999
    simulate(ids,3,counts=counts)
    # Truncation, invalid trailing padding in a correction and unknown packet.
    rejected(patch[:-1],bank)
    corrupt = bytearray(patch)
    corrupt[16+16+110+112-1] |= 1
    rejected(bytes(corrupt),bank)
    rejected(patch,{1:{}})
    corrupt = bytearray(switch)
    corrupt[16] |= 1
    rejected(bytes(corrupt),bank)
    bank[1][bytes(roots[0])][0] = 23
    assert codec.decode(patch,bank)[0,0]!=ids[0,0]


class FileTests(unittest.TestCase):
    def test_fixtures(self):
        fixtures()

    def test_all_error_counts(self):
        rng = np.random.default_rng(282)
        ids = rng.integers(0,10000,size=(65,64),dtype='<u2')
        mismatches = np.arange(64)<np.arange(65)[:,None]
        pred = (ids+mismatches)%10000
        for width in (64,96,103,128,1024):
            roots = rng.integers(0,256,size=(65,width),dtype='u1')
            for kind in (4,5):
                simulate(ids,kind,roots,pred)
        simulate(ids,3,counts=rng.integers(0,30000,size=10000))

    def test_conflict(self):
        p = np.array([[1,2],[1,2]],dtype='u1')
        y = np.zeros((2,64),dtype='<u2')
        self.assertEqual(len(index(p,y)),1)
        y[0,0] = 1
        with self.assertRaises(AssertionError):
            index(p,y)

    def test_bounds(self):
        ids = np.zeros((1,64),dtype='<u2')
        for kind,size in [(1,112),(2,107)]:
            good = codec.encode(ids,kind)
            rejected(good[:16]+b'\xff'*size,{})


if __name__=='__main__':
    unittest.main()

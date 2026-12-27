import unittest

import numpy as np

import packed_branches as pb
import packed_counts as pc
from prune_counts import predict, st


def fixture():
    rng = np.random.default_rng(2759)
    training = rng.integers(0, 27, size=(312,9), dtype=np.int64)
    training[:27,:8] = 0
    training[:27,8] = np.arange(27)
    training[-2:,:8] = 26
    training[-2:,8] = 26
    rows = np.vstack([training, rng.integers(0,27,size=(116,9),dtype=np.int64)])
    tree = st.Tree()
    tree.train(training)
    keep = {d:np.ones(len(row['contexts']),bool) for d,row in tree.levels.items()}
    return tree, keep, rows


class TestImage(unittest.TestCase):
    def setUp(self):
        self.tree, self.keep, self.rows = fixture()
        self.image = pc.pack(self.tree,self.keep)

    def check(self, tree, image):
        pc.validate(image)
        for chunk in (31,512):
            result = pc.predict(image,self.rows,chunk)
            for actual, expected in zip(result,predict(tree,self.rows),strict=True):
                np.testing.assert_array_equal(actual,expected)

    def test_bytes_and_views(self):
        self.check(self.tree,self.image)
        count = 40
        for d, keys, starts, words in pc.levels(self.image):
            for array in (keys,starts,words):
                self.assertIs(array.base,self.image)
                self.assertFalse(array.flags.writeable)
                count += array.nbytes
            self.assertEqual(len(keys)+1,len(starts))
            self.assertEqual(starts[-1],len(words))
            self.assertEqual(starts[0],0)
            np.testing.assert_array_equal(keys,self.tree.levels[d]['contexts'])
        self.assertEqual(count,len(self.image))

    def test_gaps(self):
        self.keep[2][:] = False
        self.keep[3][:] = False
        self.keep[7][:] = False
        image = pc.pack(self.tree,self.keep)
        for d in (2,3,7):
            del self.tree.levels[d]
        self.check(self.tree,image)
        self.assertGreater(pb.describe(image)['skipped_parents'],0)

    def test_root_only(self):
        for d in range(1,9):
            self.keep[d][:] = False
        image = pc.pack(self.tree,self.keep)
        for d in range(1,9):
            del self.tree.levels[d]
        self.assertEqual(len(image),76+12+27*4)
        self.check(self.tree,image)

    def test_overflow(self):
        word = pc.encode_word([pc.MAX_COUNT], [26])
        self.assertEqual(int(word[0]), ((1<<27)-1)*32+26)
        for n, i in ((0,1),(-1,2),(1,-1),(2,27),(1<<27,1),(1,32)):
            with self.assertRaises(ValueError):
                pc.encode_word([n],[i])
        for width in (0,-1,28):
            with self.assertRaises(ValueError):
                pc.offsets(np.array([width]))
        self.tree.levels[8]['contexts'][-1] = 27**8
        with self.assertRaises(ValueError):
            pc.pack(self.tree,self.keep)

    def test_corruption(self):
        for invalid in (self.image[1:],self.image[:-1],self.image+b'0',self.image[:-4]+bytes(4)):
            with self.assertRaises(ValueError):
                pc.validate(invalid)
        with self.assertRaises(ValueError):
            pc.predict(self.image,self.rows,1025)

    def test_strict_prefix(self):
        order = np.arange(sum(len(v) for d,v in self.keep.items() if d))
        root = 76+12+27*4
        item = 12+4*int(self.tree.levels[1]['distinct'][0])
        with self.assertRaises(ValueError):
            pb.prefix(self.tree,order,root-1)
        for budget,n in [(root,0),(root+item-1,0),(root+item,1),(len(self.image),len(order))]:
            mask,pick = pb.prefix(self.tree,order,budget)
            self.assertEqual(pick['kept_nonroot'],n)
            self.assertEqual(pick['spent'],len(pc.pack(self.tree,mask)))


if __name__ == '__main__':
    unittest.main()

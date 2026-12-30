"""F228 CPU controls, independent of checkpoints and corpus."""
import unittest

import numpy as np

import audit228
import fold_scatter as f


def prompts():
    return [dict(page=a//128,first=a,original=i%2,prefix_counts=[i%3,0])
            for i,a in enumerate(f.locations()[:256])]


class ScatterTests(unittest.TestCase):
    def test_pages(self):
        rows = prompts()
        self.assertEqual(len(rows),256)
        self.assertEqual(len(f.locations()),264)
        self.assertEqual(f.locations(),f.locations())
        for part in f.GAPS.values():
            grid = rows[part]
            draws = f.draw(grid)
            self.assertEqual(draws.shape,(5000,128))
            pages = np.array([r['page'] for r in grid])[draws]
            self.assertTrue((pages==np.repeat(np.arange(16,48),4)).all())
            grid[0] = dict(grid[0],page=48)
            with self.assertRaises(ValueError):
                f.draw(grid)

    def test_packed(self):
        report = b'X'*8192
        story = 'Lily'+(' ' * 300)+'Lily'
        archive = {'test':[dict(story=story)]}
        row = dict(start=2048,first=2048,target=2352,gap=300,group=2,page=16,
                   shard='test',index=0,prefix_counts=[0,0],report_row=0,
                   pair=('Lily','Lucy'),original=0)
        data = np.zeros((1,2,2,8192),np.uint8)
        for j,a in enumerate(row['pair']):
            for k,b in enumerate(row['pair']):
                raw = b'X'*2046+b'\n\n'+a.encode()+b' '*300+b.encode()
                data[0,j,k,:len(raw)] = np.frombuffer(raw,np.uint8)
        audit228.inputs([row],archive,report,data)
        for index in (0,2048,2352,8191):
            bad = data.copy()
            bad[0,0,1,index]+=1
            with self.assertRaises(AssertionError):
                audit228.inputs([row],archive,report,bad)

    def test_threshold_and_swapped_cost(self):
        rows = prompts()
        perfect = np.tile(np.eye(2)-2,(256,1,1))
        test = perfect.copy()
        for n,expected in ((103,True),(102,False)):
            test[:128] = perfect[:128]
            test[n:128] = perfect[n:128,::-1]
            record = f.record(rows,test)
            comparison = f.compare(rows,test,perfect)
            self.assertEqual(record['medium']['both'],n)
            self.assertEqual(record['medium']['reversed'],128-n)
            self.assertEqual(record['medium']['correct_bits'],2-n/128)
            self.assertEqual(record['medium']['swapped_bits'],1+n/128)
            self.assertEqual(comparison['medium']['passed'],expected)
            self.assertTrue(comparison['far']['passed'])
            self.assertEqual(comparison['medium']['lost'],128-n)
            audit228.recount_gain(rows[:128],test[:128],perfect[:128],comparison['medium'])
            comparison['medium']['lost'] += 1
            with self.assertRaises(AssertionError):
                audit228.recount_gain(rows[:128],test[:128],perfect[:128],comparison['medium'])


if __name__=='__main__':
    unittest.main()

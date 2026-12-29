"""Exercise masked pairing, stable identification and repeated-text checks."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import tree_blind as review
from story_blind import as_text


class MaskedTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        (root/'Dense-1461-final.pt').write_bytes(b'first')
        (root/'Tree-1461-final.pt').write_bytes(b'second')
        sha = review.digest(root/'Tree-1461-final.pt')
        (root/'verified.json').write_text(as_text(
            dict(fits={'Tree-1461': dict(final=dict(checkpoint_sha=sha))})))
        def rows(text):
            return [dict(prompt=str(i), continuation=text, hex=text.encode().hex(), n=len(text),
                         seed=14600+i, stopped=True) for i in range(8)]
        dense = dict(rows=rows('a\n\n'), sha=review.digest(root/'Dense-1461-final.pt'))
        data = dict(temperature=.8, max_bytes=720, fits={'Dense-1461':dense})
        (root/'samples.json').write_text(as_text(data))
        tree = dict(rows=rows('b\n\n'), sha=sha, temperature=.8, max_bytes=720,
                    seed=1461, arm='Tree', capacity=8192)
        tree['rows_sha'] = hashlib.sha256(json.dumps(tree['rows'], sort_keys=True).encode()).hexdigest()
        (root/'tree-8192-1461.json').write_text(as_text(tree))

    def test_mask_and_repeat(self):
        root = self.root
        review.run('mask', 8192, root, root)
        folder = root/'review-8192'
        masked = review.read(folder/'blind.json')
        scores = []
        for row in masked:
            self.assertEqual(set(row), {'left','right','id','prompt'})
            def score(side):
                return dict(prompt=1, fluent=1, consistent=int(row[side][0]=='a'), loop=0, note='ok')
            scores.append(dict(id=row['id'], left=score('left'), right=score('right')))
        (folder/'ratings.json').write_text(as_text(scores))
        items, key = review.sheets(root, root, 8192)
        result = review.summarize('test', folder, items, key)
        self.assertEqual(result['totals']['Dense-1461']['consistent'], 8)
        self.assertEqual(result['totals']['Tree-1461']['consistent'], 0)
        (folder/'summary.json').write_text(as_text(result))
        (root/'review').symlink_to(folder)
        self.assertEqual(review.compare(root, folder, key)['agree'], 8)
        scores[0]['right']['consistent'] = 2
        (folder/'ratings.json').write_text(as_text(scores))
        with self.assertRaises(AssertionError):
            review.compare(root, folder, key)
        with self.assertRaises(AssertionError):
            review.summarize('test', folder, items, key)

    def test_checkpoint_change(self):
        (self.root/'Tree-1461-final.pt').write_bytes(b'other')
        with self.assertRaises(AssertionError):
            review.sheets(self.root, self.root, 8192)


if __name__ == '__main__':
    unittest.main()

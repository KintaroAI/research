"""F598. Check release times, unique focal pairs, paired distractions and shortcut scores."""
import unittest
from memory_interruptions import schedule,locate,KEYS,literal,check_timeline,stale_fixture


class TestRecall(unittest.TestCase):
    def test_stream(self):
        self.assertEqual(stale_fixture(),6)
        for fresh in (False,True):
            sources,rows=schedule("pilot",fresh)
            self.assertEqual(len(sources),8192)
            self.assertEqual(len(rows),256)
            addresses=[literal(s[0]) for s in sources]
            queries=[literal(r["left"]) for r in rows]
            def keys(v):
                return {k:v for k in KEYS}
            answers,cost=locate(keys(addresses),keys(queries),[r["cutoff"] for r in rows])
            for r,a in zip(rows,answers):
                r["refs"]=a
            check_timeline(sources,rows)
            for i,r in enumerate(rows):
                self.assertEqual(r["cutoff"],rows[i^3]["cutoff"])
                self.assertNotEqual(r["cutoff"],rows[i^1]["cutoff"])
                self.assertEqual(r["left"],rows[i^1]["left"])
                self.assertEqual(r["refs"].keys(),set(KEYS))
            self.assertEqual(cost["literal"]["writes"],8192)


if __name__=="__main__":
    unittest.main()

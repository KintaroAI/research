"""Offline guide tests with synthetic source files, no training data or browser required."""
from html.parser import HTMLParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import unquote

if __package__:
    from . import fold_guide as g
else:
    import fold_guide as g


class Inspect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = []
        self.assets = []

    def handle_starttag(self,tag,attrs):
        values = dict(attrs)
        if 'id' in values:
            self.ids.append(values['id'])
        if 'href' in values:
            self.links.append(values['href'])
        if 'src' in values:
            self.assets.append(values['src'])


def fixture(folder,wrap=False):
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'setup.json').write_text('{}')
    data = dict(setup=g.digest(folder/'setup.json'),decision='negative')
    (folder/'scores.json').write_text(json.dumps(data))
    if wrap:
        data['saved']=g.digest(folder/'scores.json')
    (folder/'verified.json').write_text(json.dumps(data))
    return data


def names(n,k):
    return dict(n=n,both=k,scores=[[[0,-1],[-1,0]] if i<k else [[0,0],[0,-1]] for i in range(n)])


class GuideTests(unittest.TestCase):
    def test_carries(self):
        for n in range(65):
            result = g.ranges(n)
            live,old = result['live'],result['archive']
            self.assertEqual(len(live),n.bit_length())
            self.assertEqual(len(old),2*(n-n.bit_length()))
            self.assertEqual(len(set(live+old)),len(live)+len(old))
            self.assertEqual([k for i,w in live for k in range(i,i+w)],list(range(n)))
            # Independently split the newest eligible root until the fixed budget.
            expected = [1<<k for k in reversed(range(n.bit_length())) if n & (1<<k)]
            while len(expected)<n.bit_length():
                i = max(k for k,w in enumerate(expected) if w>1)
                expected[i:i+1] = [expected[i]//2]*2
            self.assertEqual([w for _,w in live],expected)
            for start,width in live+old:
                if width>1:
                    self.assertIn((start,width//2),old)
                    self.assertIn((start+width//2,width//2),old)
        self.assertEqual([w for _,w in g.ranges(8)['live']],[4,2,1,1])
        self.assertEqual([w for _,w in g.ranges(9)['live']],[4,2,2,1])
        self.assertRaises(ValueError,g.ranges,-1)

    def test_integrity(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for wrap in (False,True):
                expected=fixture(folder,wrap)
                data,sha=g.verified(folder)
                self.assertEqual(data,expected)
                self.assertEqual(sha,g.digest(folder/'verified.json'))
                self.assertRaises(ValueError,g.verified,folder,'0'*64)
                (folder/'setup.json').write_text('invalid')
                self.assertRaises(ValueError,g.verified,folder)
                fixture(folder,wrap)
                (folder/'scores.json').write_text('invalid')
                self.assertRaises(ValueError,g.verified,folder)
            (folder/'verified.json').unlink()
            self.assertIsNone(g.verified(folder))

    def test_no_partial_claims(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            staged=folder/'233/001_depth'
            staged.mkdir(parents=True)
            (staged/'scores.json').write_text('{"decision":"success"}')
            plots,src=g.collect(folder,batch=folder)
            self.assertEqual(list(plots),['cover'])
            self.assertTrue(all('file' not in entry for entry in src))
            self.assertRaises(ValueError,g.collect,folder,batch=folder,required=[233])

    def test_blocked_setup(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'235/001_deep'
            folder.mkdir(parents=True)
            doc=folder/'setup.json'
            doc.write_text(json.dumps(dict(dense={'1461':names(96,47),'1462':names(96,56)})))
            self.assertRaises(ValueError,g.collect,root,batch=root)
            with patch.object(g,'STOPPED',g.digest(doc)):
                plots,src=g.collect(root,batch=root)
                self.assertTrue(plots['stopped'])
                self.assertEqual(plots[235]['1461']['Dense']['far'],[47,96])
                self.assertEqual(next(r for r in src if r['id']==235)['verdict'],'blocked at setup')
                self.assertRaises(ValueError,g.collect,root,batch=root,required=[235])

    def test_story_recount(self):
        self.assertEqual(g.score(names(128,52)),[52,128])
        # A tie in one spelling must never count toward a pair.
        item=names(96,5)
        item['both']=6
        self.assertRaises(ValueError,g.score,item)
        item['both']=5
        item['scores'][2][0][0]=float('nan')
        self.assertRaises(ValueError,g.score,item)
        two=dict(medium=dict(n=128,both=5),far=dict(n=128,both=10),
                 scores=names(128,5)['scores']+names(128,10)['scores'])
        self.assertEqual(g.score(two,'far'),[10,128])
        self.assertEqual(g.score(two,'medium'),[5,128])

    def test_curve_arms_use_keys(self):
        # The second start trains the same arms in reverse order.
        story = dict(medium=dict(n=128,both=90),far=dict(n=128,both=50),
                     scores=names(128,90)['scores']+names(128,50)['scores'])
        arms = {'Dense':dict(text=dict(bpb=.76),shift=story,scatter=story),
                'Fold128':dict(text=dict(bpb=.75),shift=story,scatter=story)}
        inp = {s:{str(k):dict(reversed(list(arms.items()))) if s=='1462' and k else arms
                  for k in (0,500,2000,5000)} for s in g.STARTS}
        data = g.extract(231,dict(results=inp))
        self.assertEqual(data['1462']['5000']['Dense']['loss'],.76)
        self.assertEqual(data['1462']['5000']['Fold128']['loss'],.75)
        self.assertEqual(data['1461']['0']['Dense']['scatter']['far'],[50,128])

    def test_search_denominators(self):
        policy = dict(**names(128,108),correct_bits=4.65,base_pooled=dict(count=46,both=35),
                      vs=dict(Base=dict(ci=[.02,.17])),
                      cost=dict(dots=100,padded=120,heads=8,queries=2))
        data = g.extract(236,dict(results={s:dict(Key4=policy) for s in g.STARTS}))
        item = data['1461']['Key4']
        self.assertEqual(item['far'],[108,128])
        self.assertEqual(item['pooled'],[35,46])
        self.assertEqual(item['dots'],12.5)
        self.assertEqual(item['padded'],15)

    def test_isolated_document(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'new study #1'
            fixture(folder)
            plots,source=g.collect(root,runs={999:folder},titles={999:'Read <this>'},required=[999])
            plots['example-data']='</script><img src="bad">'
            page=g.html(plots,source,root)
            self.assertIn('Read &lt;this&gt;',page)
            self.assertNotIn('__PLOTS__',page)
            self.assertEqual(page.count('<section '),5)
            parser=Inspect()
            parser.feed(page)
            self.assertEqual(parser.assets,[])
            self.assertEqual(len(set(parser.ids)),len(parser.ids))
            for link in parser.links:
                if link.startswith('#'):
                    self.assertIn(link[1:],parser.ids)
                else:
                    self.assertTrue((root/unquote(link)).is_file())
            self.assertIn('new%20study%20%231/verified.json',parser.links)


if __name__=='__main__':
    unittest.main()

"""Offline F310 guide tests. All default fixtures are invented JSON records."""
from contextlib import redirect_stderr
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from html.parser import HTMLParser
from io import StringIO
from itertools import permutations
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import subword_wide_guide as guide


def examples():
    rng = np.random.default_rng(41)
    words = np.empty((48,2,8),dtype=object)
    for c,family in enumerate(guide.GROUPS):
        for j in (0,1):
            words[j::2,:,c] = rng.permutation(2*list(permutations(family,2)))
    text = []
    for i,(e,s,c) in enumerate(np.ndindex(48,2,8)):
        early = (e+s)%2==0
        marker = words[e,s,c]
        line = (f'Tom saw a little {marker} beside the path and called his friends over to look. {i}'
                if early else f'Mia went to the park that morning to see the new {marker} for herself. {i}')
        text.append(line)
    return [dict(query=t,target=text[i^8],group=i%8) for i,t in enumerate(text)]


@lru_cache(maxsize=1)
def draws():
    rng = np.random.default_rng(3101)
    return np.hstack([p+2*rng.integers(24,size=(5000,24)) for p in range(2)])


def stats(x):
    scores = np.asarray(x,float).reshape(48,-1).mean(1)
    return dict(episodes=scores.tolist(),estimate=float(scores.mean()),
                ci95=np.quantile(scores[draws()].mean(1),[.025,.975]).tolist())


def mock_report():
    records = examples()
    views,paired,checks = {},{},{}
    for k in guide.READERS+guide.OTHER:
        count = dict(Adjacent=4,Protected=4,Next=3,Synopsis=5,Both=4,Rotate=1,Mean=1).get(k,1)
        matrix = np.zeros((48,2,8,8))
        for e,s,c in np.ndindex(48,2,8):
            hit = (c+e+s)%8<count
            choose = c if hit else (c+1+e%7)%8
            matrix[e,s,c,choose] = 1
        if k=='Next':
            matrix[0,0,:2] = [0.5,0.5,0,0,0,0,0,0]
        if k=='Frequency':
            matrix.fill(1/8)
        hit = matrix.diagonal(axis1=2,axis2=3)
        view = views[k] = dict(confusion=matrix.mean((0,1)).tolist(),families=hit.mean((0,1)).tolist(),
            directions=hit.mean((0,2)).tolist(),ties=int((matrix.max(3)<1).sum()),
            intact=stats(hit),neutral=stats(np.full(48,.125)),rotated=stats(hit*.75),fixed=stats(hit*.5),
            unique=768,variance=.8,largest=1/768)
        if k not in guide.READERS:
            continue
        exact = np.ones(768,dtype=bool)
        marker = np.ones(768,dtype=bool)
        decoded = []
        for j,record in enumerate(records):
            original = record['query']
            copy = original
            if k in ('Adjacent','Next','Synopsis') and j%3!=0:
                copy = original.replace('friends','brother').replace('Mia','He')
            elif k in ('Protected','Both') and j%31==0:
                copy = original.replace('Tom','Mary').replace('Mia','Mary')
            if k=='Adjacent' and j%13==0:
                copy = guide.MARKER.sub(' thing',original)
                marker[j] = False
            if k=='Rotate' and j%4==0:
                copy = '</script><script>bad()</script>'
                marker[j] = False
            if k=='Synopsis' and j%4==0:
                copy = r'Tree \x8b café & <clock> 🐚'
                marker[j] = False
            exact[j] = copy==original
            decoded.append(copy)
        words,whole = (array.reshape(48,2,8) for array in (marker,exact))
        view.update(marker=stats(words),exact=stats(whole),token=stats((15+whole)/16),uniform=stats(whole/8),
                    joint=stats(hit*whole[:,::-1]),marker_return=stats(hit*words[:,::-1]),donor=stats(np.full(48,.15)))
        if k!='Mean':
            views[k+'Root'] = deepcopy(view)
        for i,choice in enumerate(matrix.reshape(768,8)):
            col = int(choice.argmax())
            j = ((i//8)^1)*8+col
            records[i][k] = dict(choice=col,tied=int((choice>0).sum()),original=records[j]['query'],read=decoded[j])
    def contrast(a,b):
        return stats(np.subtract(a['episodes'],b['episodes']))
    for name in ['Adjacent','Protected']:
        v = views[name]
        paired[name] = {k:contrast(v['intact'],other['intact']) for k,other in views.items() if k!=name}
        paired[name]['neutral'] = contrast(v['intact'],v['neutral'])
        checks[name] = True
    p = views['Protected']
    paired['joint'] = dict(uniform=contrast(p['joint'],p['uniform']),adjacent=contrast(p['joint'],views['Adjacent']['joint']))
    checks['combined'] = True
    return dict(views=views,paired=paired,checks=checks,decision='success'),records


def save(path,record):
    path.write_text(json.dumps(record,allow_nan=False,sort_keys=True))
    return sha256(path.read_bytes()).hexdigest()


def fixture(root,batch=False,setup=False):
    folder = root/('310' if batch else 'llm-fundamentals/exp_00310')/'001_breadth'
    folder.mkdir(parents=True,exist_ok=True)
    report,records = mock_report()
    report['examples'] = save(folder/'examples.json',records)
    report['setup'] = save(folder/'setup.json',dict(f313='0'*64)) if setup else '0'*64
    save(folder/'scores.json',report)
    return save(folder/'verified.json',report)


class CheckHTML(HTMLParser):
    def __init__(self,text):
        super().__init__()
        self.links,self.ids = set(),[]
        self.feed(text)
    def handle_starttag(self,tag,attrs):
        attrs = dict(attrs)
        if 'href' in attrs:
            self.links.add(attrs['href'])
        if 'id' in attrs:
            self.ids.append(attrs['id'])


class WideGuideTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.pin = fixture(cls.root)
        cls.folder = cls.root/'llm-fundamentals'/'exp_00310'/'001_breadth'
        cls.result = guide.load(cls.folder/'verified.json')
        cls.records = guide.load(cls.folder/'examples.json')
        cls.page = guide.collect(cls.root,cls.pin)

    def test_json_only(self):
        self.assertEqual(sorted(x.name for x in self.folder.iterdir()),
                         ['examples.json','scores.json','verified.json'])
        v = json.loads(self.page['payload'])
        self.assertEqual(len(v['rows']),768)
        self.assertEqual(set(v['methods']),set(guide.READERS))
        self.assertEqual(set(v['confusion']),set(guide.ALL))
        for k in guide.READERS:
            view = self.result['views'][k]
            self.assertEqual(v['facts'][k],[f"{100*view[f]['estimate']:.2f}%"
                             for f in ['intact','marker_return','joint']])
        for i,item in enumerate(self.records):
            self.assertEqual(''.join(v['rows'][i]),item['query'])
            self.assertEqual(''.join(v['rows'][i^8]),item['target'])
            for k,trial in v['methods'].items():
                dest = ((i//8)^1)*8+trial['choice'][i]
                self.assertEqual(''.join(v['rows'][dest]),item[k]['original'])
                self.assertEqual(trial['read'][dest],item[k]['read'])
                self.assertEqual(trial['ties'][i],item[k]['tied'])
        self.assertEqual(self.page,guide.collect(self.root/'llm-fundamentals',self.pin.upper()))

    def test_cli_and_escaping(self):
        out = self.root/'preview'/'wide.html'
        guide.main(['--pin',self.pin,'--data',str(self.root),'-o',str(out)])
        text = out.read_text()
        self.assertLess(out.stat().st_size,1_500_000)
        self.assertNotIn('</script><script>bad()',text)
        self.assertNotIn('http:',text)
        self.assertNotIn('https:',text)
        self.assertIn('F313',text)
        self.assertIn('Content-Security-Policy',text)
        parsed = CheckHTML(text)
        self.assertEqual(len(set(parsed.ids)),len(parsed.ids))
        self.assertEqual({name for name in parsed.links if not name.startswith('#')},
                         {'reports.html#f310','index.html'})
        self.assertTrue({'example','groups','controls','evidence','recovery','heat'}<=set(parsed.ids))
        for filename in ('index.html','reports.html','bad.txt'):
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                guide.main(['--data',str(self.root),'--pin',self.pin,'-o',filename])

    def test_tied_choices(self):
        v = json.loads(self.page['payload'])
        k = v['methods']['Next']
        self.assertEqual(k['choice'][:2],[0,0])
        self.assertEqual(k['ties'][:2],[2,2])
        self.assertLess(self.result['views']['Next']['intact']['episodes'][0],1)
        bad = deepcopy(self.records)
        bad[0]['Next']['tied'] = 1
        with self.assertRaisesRegex(ValueError,'tie'):
            guide.winners(bad,'Next',self.result['views']['Next'])

    def test_bad_example_links(self):
        for what in ('target','word','group','choice','read'):
            records = deepcopy(self.records)
            if what=='target':
                records[0]['target'] = 'other'
            if what=='word':
                records[8]['query'] = records[0]['target'] = 'They had fun.'
            if what=='group':
                records[0]['group'] = 2
            if what=='choice':
                records[0]['Next']['choice'] = 7
            if what=='read':
                records[0]['Next']['read'] = 'other'
            with self.subTest(what=what),self.assertRaises(ValueError):
                guide.fragments(records)
                guide.winners(records,'Next',self.result['views']['Next'])

    def test_displayed_text_cannot_establish_id_equality(self):
        records = deepcopy(self.records)
        # Same visible strings are compatible with fewer exact ID matches.
        for trial in records:
            trial['Adjacent']['read'] = trial['Adjacent']['original']
        guide.winners(records,'Adjacent',self.result['views']['Adjacent'])
        for trial in records:
            trial['Adjacent']['read'] = 'changed'
        with self.assertRaisesRegex(ValueError,'return rate'):
            guide.winners(records,'Adjacent',self.result['views']['Adjacent'])

    def test_negative_primary_independent_of_secondary(self):
        head = deepcopy(self.result)
        head['views']['Adjacent']['largest'] = .10
        head['checks']['Adjacent'] = False
        head['decision'] = 'negative'
        guide.verify_scores(head)
        text = guide.html(dict(self.page,record=head))
        self.assertIn('Adjacent search <b>Did not pass',text)
        self.assertIn('Protected combined <b>Passed',text)

    def test_unbalanced_panel(self):
        records = deepcopy(self.records)
        # Reuse a different pair in the same group while preserving valid text and reverse links.
        for k in (0,8):
            row = records[k]
            variant = next(v for v in guide.GROUPS[0] if ' '+v+' ' not in row['query']+row['target'])
            records[k^8]['target'] = row['query'] = guide.MARKER.sub(' '+variant,row['query'])
        with self.assertRaisesRegex(ValueError,'Unbalanced'):
            guide.fragments(records)

    def test_bound_scores(self):
        for key in ['confusion','families','exact','ci95','checks','difference']:
            data = deepcopy(self.result)
            v = data['views']['Protected']
            if key=='checks':
                data['checks']['combined'] = False
            elif key=='difference':
                data['paired']['Adjacent']['Mean'] = stats(np.zeros(48))
            elif key=='exact':
                v[key] = stats(np.ones(48))
            elif key=='ci95':
                v['intact'][key][0] = -.2
            elif key=='confusion':
                v[key][0][0] = 0.
            else:
                v[key][1] = 0.
            with self.subTest(key=key),self.assertRaises(ValueError):
                guide.verify_scores(data)

    def test_pins_and_batch(self):
        with self.assertRaisesRegex(ValueError,'digest'):
            guide.collect(self.root,'bad')
        with self.assertRaisesRegex(ValueError,'Digest'):
            guide.collect(self.root,'a'*64)
        root = self.root/'batch'
        pin = fixture(root,batch=True,setup=True)
        page = guide.collect(None,pin,batch=root)
        self.assertEqual(page['payload'],self.page['payload'])
        for name in ('examples','scores','setup'):
            path = root/'310'/'001_breadth'/(name+'.json')
            prior = path.read_bytes()
            path.write_bytes(b'{}')
            with self.assertRaises(ValueError):
                guide.collect(None,pin,batch=root)
            path.write_bytes(prior)
        directory = root/'310'/'001_breadth'
        wrong = guide.load(directory/'verified.json')
        wrong['setup'] = save(directory/'setup.json',dict(previous='0'*64))
        save(directory/'scores.json',wrong)
        pin = save(directory/'verified.json',wrong)
        with self.assertRaisesRegex(ValueError,'filtered F313'):
            guide.collect(None,pin,batch=root)

    @unittest.skipUnless(os.getenv('F310_PIN'),'Set F310_PIN to verify the published inputs')
    def test_local_archive(self):
        page = guide.collect(os.getenv('SUBWORD_DATA',guide.BASE),os.environ['F310_PIN'],os.getenv('SUBWORD_BATCH'))
        self.assertIn('768',guide.html(page))


if __name__=='__main__':
    unittest.main()

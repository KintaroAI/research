"""Offline guide tests. Synthetic fixtures require only NumPy and Python.

Set SUBWORD_BATCH to check a live staged snapshot without opening model files.
"""
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from urllib.parse import unquote

import numpy as np

import subword_guide as guide


def dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True), encoding='utf-8')
    return guide.digest(path)


def bundle(folder, data=None, setup=None):
    folder.mkdir(parents=True, exist_ok=True)
    src = dump(folder/'setup.json', setup or {})
    record = dict(data or {}, decision='success')
    if 'training' in record:
        record['training']['setup'] = src
    else:
        record['setup'] = src
    dump(folder/'scores.json', record)
    return dump(folder/'verified.json', record)


def transfer():
    point = dict(estimate=.5, ci95=[.35, .65])
    comparison = dict(half_credit=point, joint=point, near_minus_far=point)
    query = dict(input=' Then Tom gave the ball to Lily.', decoded=' Query')
    fixed = [dict(kind='fixed', group=i, comparison=i, query=query, paraphrase=query,
                  reversed=query, similarity=[None,None], chosen='tie') for i in range(4)]
    return dict(primary='centered', retrieval=dict(same_order=comparison, opposite_order=comparison),
                direct=dict(event=.8, exact_span=.8), centered={'all':dict(tied=1.)}, examples=fixed)


def fixture(root):
    """Build abbreviated, entirely artificial records, with the real array shapes."""
    def folder(n):
        path = root/str(n)/('001_'+guide.RUNS[n][0])
        path.mkdir(parents=True, exist_ok=True)
        return path
    pins = {}
    corpus = folder(257)
    pieces = [(' piece'+str(i)).encode().hex() for i in range(10000)]
    pieces[0] = b'</script><img src="bad">'.hex()
    pieces[1] = b' word'.hex()
    pieces[2] = b'.'.hex()
    pieces[3] = b'\xc3'.hex()
    pieces[4] = b'\xa9'.hex()
    artifact = dump(corpus/'pieces.json', pieces)
    totals = dict(bytes=40, tokens=10, payload_bytes=20, bytes_per_token=4.)
    pins[257] = bundle(corpus,dict(splits={k:totals for k in ('train','validation','report')}),
                       dict(vocab=10000,artifacts={'pieces.json':artifact}))
    ids = np.ones((16384,8),dtype='<i8')
    ids[0] = np.arange(8)
    ids[-1] = 0
    ids[8192] = 2
    pred = np.broadcast_to(ids,(5,16384,8)).astype('<u2')
    pred[1]=np.roll(ids,8192,axis=0)
    pred[2,:,:4]=12
    pred[3,:,4:]=13
    pred[4]=ids[:,::-1]
    for number in (259,264):
        store = folder(number)
        arms, updates = {}, {}
        for name in guide.ARMS[number]:
            width = (3*int(name[-1]) if number==264 else (3 if name=='Hard' else 1024))
            condition = dict(acc=.5,exact=.25,bits=3.,positions=[.5]*8)
            sample = {key:condition for key in guide.TESTS}
            arms[name] = dict(**sample,n=16384,wire_bytes=width,source_bytes=16,
                              slot_top=[.2,.2],slot_used=[42,42],slot_entropy=[5.,5.],
                              pairs=42,top=.2,entropy=5.,ceiling=.25,rank=[2.,2.],passes=False)
            h = dict(acc=.5,shuffle=.25,top=.2,pairs=42)
            archive=store/(name+'.npz')
            np.savez_compressed(archive,ids=ids,pred=pred)
            updates[name] = dict(history={'5000':h},steps=5000,raw=guide.digest(archive))
        data = dict(arms=arms,updates=updates)
        if number==264:
            data['events'] = {name:transfer() for name in arms}
        pins[number] = bundle(store,data,dict(f257=pins[257]))
    recursive = folder(263)
    ids = np.ones((2048,64),dtype='<i8')
    pred = np.ones((4,4,2048,64),dtype='<u2')
    for d in range(4):
        pred[d,0] = 7+d
        pred[d,1] = 99
    rec, changes = {}, {}
    for name in ('Vector','Mean'):
        condition = dict(acc=.75, exact=.1, leaves=.2)
        rec[name] = dict(levels=[dict(clean=condition,shuffle=condition)]*4,
                         descent={'31':dict(match=.75,cosine=.3,swapped=.1)})
        np.savez_compressed(recursive/(name+'.npz'),ids=ids,pred=pred)
        changes[name]=dict(steps=10000,raw=guide.digest(recursive/(name+'.npz')))
    pins[263]=bundle(recursive,dict(arms=rec,updates=changes),dict(f257=pins[257],f259=pins[259]))
    return pins


class AuditPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=[]
        self.links=[]
        self.external=[]
        self.parts=[]
        self.reading=False

    def handle_starttag(self,tag,attrs):
        attr=dict(attrs)
        if 'id' in attr:
            self.ids.append(attr['id'])
        if 'href' in attr:
            self.links.append(attr['href'])
        if 'src' in attr or tag in ('link','iframe','object','form'):
            self.external.append(tag)
        if tag=='script' and attr.get('id')=='payload':
            self.reading=True

    def handle_data(self,data):
        if self.reading:
            self.parts.append(data)

    def handle_endtag(self,tag):
        if tag=='script':
            self.reading=False

    def check(self,case,base):
        case.assertEqual(len(self.ids),len(set(self.ids)))
        case.assertEqual(self.external,[])
        for link in self.links:
            if link.startswith('#'):
                case.assertIn(link[1:],self.ids)
            else:
                case.assertNotIn('://',link)
                path=Path(unquote(link))
                case.assertFalse(path.is_absolute())
                case.assertTrue((base/path).is_file(),link)
        return json.loads(''.join(self.parts))


class TestGuide(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)

    def test_empty_and_in_progress(self):
        path=self.base/'259/001_slots'
        path.mkdir(parents=True)
        dump(path/'setup.json',{})
        dump(path/'scores.json',dict(secret='unverified'))
        result=guide.collect(batch=self.base)
        text=guide.html(result,self.base)
        self.assertIn('Awaiting verification',text)
        self.assertNotIn('unverified',text)
        self.assertNotIn('id="row"',text)
        check=AuditPage()
        check.feed(text)
        check.check(self,self.base)
        with self.assertRaisesRegex(ValueError,'Required'):
            guide.collect(batch=self.base,required=[259])

    def test_future_hook_and_local_links(self):
        folder=self.base/'265/001_a b#'
        pin=bundle(folder,{'score':17})
        self.addCleanup(guide.SECTIONS.pop,265,None)
        guide.SECTIONS[265]=lambda data: ('More tests','<extra>', ['ID','Count'],[['A',data['score']]])
        page=guide.collect(batch=self.base,pins={265:pin},extras={265:'<script>bad</script>'})
        text=guide.html(page,self.base/'browser')
        (self.base/'browser').mkdir()
        self.assertIn('001_a%20b%23/verified.json',text)
        self.assertIn('<td>17</td>',text)
        self.assertIn('&lt;extra&gt;',text)
        self.assertNotIn('<script>bad',text)
        check=AuditPage()
        check.feed(text)
        check.check(self,self.base/'browser')
        (folder.parent/'001_b').mkdir()
        with self.assertRaisesRegex(ValueError,'ambiguous'):
            guide.collect(batch=self.base,extras={265:'Next'})
        self.assertIn(265,guide.collect(batch=self.base,runs={265:folder})['studies'])

    def test_published_layout_and_cli(self):
        folder=self.base/'llm-fundamentals/exp_00265/001_extra'
        sha=bundle(folder)
        out=self.base/'reports/index.html'
        guide.main(['--data',str(self.base),'--extra','265=Follow-up','--pin','F265='+sha,
                    '--require','265','--out',str(out)])
        self.assertIn('../llm-fundamentals/exp_00265/001_extra/verified.json',out.read_text())
        self.assertIn(265,guide.collect(folder.parent.parent,extras={265:'Follow-up'})['studies'])
        self.assertEqual(guide.assignments(['F266=abc=def']),{266:'abc=def'})
        with self.assertRaisesRegex(ValueError,'duplicate'):
            guide.assignments(['F266=a','266=b'])

    def test_bad_hash_stops_and_dependencies_match(self):
        path=self.base/'265/001_extra'
        pin=bundle(path,dict(training={}))
        self.assertTrue(guide.checked(path,pin)[0])
        with self.assertRaisesRegex(ValueError,'pinned'):
            guide.checked(path,'0'*64)
        dump(path/'setup.json',dict(bad=True))
        with self.assertRaisesRegex(ValueError,'setup hash'):
            guide.checked(path,pin)
        pin=bundle(path)
        dump(path/'scores.json',dict(bad=True))
        with self.assertRaisesRegex(ValueError,'scores hash'):
            guide.checked(path,pin)
        bundle(path)
        other=self.base/'266/001_extra'
        bundle(other,setup={'f265':'0'*64})
        with self.assertRaisesRegex(ValueError,'different F265'):
            guide.collect(batch=self.base,extras={265:'one',266:'two'})

    def test_byte_boundaries(self):
        result=guide.fragment([0,1,2],[b' A',b'\xc3',b'\xa9'])
        self.assertEqual(result['text'],' Aé')
        self.assertEqual(result['pieces'],[' A','0xc3','0xa9'])
        with self.assertRaisesRegex(ValueError,'Non-text'):
            guide.fragment([-1],[b'bad'])

    def test_discrete_group_order_and_half_precision(self):
        wire=np.array([0x23,0x61,0x45,0xff,0x0f,0x00],dtype='u1')
        decoded=guide.packet(wire,6)
        self.assertEqual(decoded['left'],'291 · 4095')
        self.assertEqual(decoded['right'],'1110 · 0')
        self.assertEqual(decoded['wire'],'23 61 45 ff 0f 00')
        slots=np.zeros((2,256),dtype='<f2')
        slots[0,:3]=[.5,-.25,1]
        slots[1,:3]=[-.125,0,.5]
        label=guide.packet(slots.view('u1').ravel(),1024)
        self.assertIn('0.5000, -0.2500, 1.0000',label['left'])
        self.assertIn('-0.1250, 0.0000, 0.5000',label['right'])
        with self.assertRaises(ValueError):
            guide.packet(wire,3)

    def test_selectors_reconstruction_and_tree(self):
        pins=fixture(self.base)
        page=guide.collect(batch=self.base,pins=pins)
        output=guide.html(page,self.base)
        check=AuditPage()
        check.feed(output)
        payload=check.check(self,self.base)
        self.assertNotIn('<img src="bad">',output)
        row=payload['examples']['F259 Vector'][0]
        self.assertEqual(row['donor']['ids'],[2]*8)
        self.assertEqual(row['answers'][0],row['source'])
        self.assertEqual(row['answers'][1],row['donor'])
        self.assertEqual(row['answers'][4]['ids'],list(reversed(range(8))))
        self.assertEqual([a['ids'][0] for a in payload['blocks']['F263 Mean'][1]['answers']],[7,8,9,10])
        self.assertEqual(len(payload['roles']),3)
        self.assertIn('F264 G4',payload['examples'])
        self.assertIn('1,024 B',output)
        self.assertIn('12 B',output)
        self.assertEqual(len(re.findall('class="heat-panel"', output)),6)
        self.assertIn('id="block-depth"',output)
        self.assertNotIn('id="block-depth"',guide.html(guide.collect(batch=self.base,pins=pins,examples=False),self.base))

    def test_missing_or_corrupt_examples(self):
        pins=fixture(self.base)
        raw=self.base/'259/001_slots/Hard.npz'
        raw.unlink()
        page=guide.collect(batch=self.base,pins=pins)
        self.assertNotIn('F259 Hard',page['examples'])
        self.assertTrue(any('F259 Hard' in s for s in page['notices']))
        raw.write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError,'Hard.npz SHA-256'):
            guide.collect(batch=self.base,pins=pins)
        raw.unlink()
        (self.base/'257/001_corpus/pieces.json').write_bytes(b'wrong')
        with self.assertRaisesRegex(ValueError,'pieces.json SHA-256'):
            guide.collect(batch=self.base,pins=pins)

    @unittest.skipUnless(os.environ.get('SUBWORD_BATCH'),'optional staged archive check')
    def test_live_archive(self):
        page=guide.collect(batch=Path(os.environ['SUBWORD_BATCH']),required=(257,258,259,260,262))
        text=guide.html(page,self.base)
        check=AuditPage()
        check.feed(text)
        payload=check.check(self,self.base)
        self.assertEqual(payload['examples']['F259 Vector'][0]['source']['text'],'Once upon a time, in a small')
        self.assertEqual(payload['examples']['F262 Spread'][0]['source']['text'],'Once upon a time, in a small')
        self.assertEqual(len(payload['roles'][0]),4)
        self.assertIn('wire',payload['examples']['F262 Spread'][0]['packet'])
        self.assertNotIn('wire',payload['examples']['F259 Vector'][0]['packet'])
        if 263 in page['studies']:
            for arm in ('F263 Mean','F263 Vector'):
                self.assertEqual(len(payload['blocks'][arm]),len(guide.BLOCKS))
                for row in payload['blocks'][arm]:
                    self.assertEqual([len(a['roots']) for a in row['answers']],[8,4,2,1])
                    self.assertEqual(row['answers'][-1]['roots'][0],row['answers'][-1]['text'])
        if 264 in page['studies']:
            for n in (1,2,4):
                wire=payload['examples'][f'F264 G{n}'][0]['packet']['wire']
                self.assertEqual(len(bytes.fromhex(wire)),3*n)
        for marker in ('fetch(', '.innerHTML', 'eval('):
            self.assertNotIn(marker,text)


if __name__=='__main__':
    unittest.main()

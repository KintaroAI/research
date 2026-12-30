"""F305 viewer tests. Fixtures below are invented. No weights or experiment records are needed."""
from base64 import b64decode
from contextlib import redirect_stderr
from hashlib import sha256
from html.parser import HTMLParser
from io import StringIO
import json
import os
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

import subword_rewrite_guide as guide

eq = np.testing.assert_array_equal


def fake_panel():
    """Small synthetic vocabulary, 64-token stories and complete reversal pairs."""
    vocab = {b'.':0,b',':1,b'\xff':2,b'</script><script>invalid()</script>':3}

    def word(s):
        return vocab.setdefault(s,len(vocab))

    for w in guide.NAMES+guide.OBJECTS+guide.VERBS+'blue red green yellow black white'.split():
        word((' '+w).encode())

    def ids(s):
        parts = re.findall(rb' ?[a-zA-Z]+|[.,]',s.encode())
        assert b''.join(parts)==s.encode()
        return [word(p) for p in parts]

    paragraphs = [
        'One sunny morning, Lily found a little red ball beside the old apple tree.',
        'She knew that her friend Tom was looking for his favorite toy.',
        'They ran around the garden, laughing as they went.',
        'Then they made up a game of their own, with a big basket for a goal.',
        'It was their best game ever.'
    ]
    stream = ids(' '.join(paragraphs))[:63]
    assert len(stream)==63
    x = np.array([stream+[word(f' {i}'.encode())] for i in range(2048)],dtype='<u2')
    background = [
        'The sun was shining in the sky and the wind was blowing through the leaves.',
        'Some children were running on the grass and others were playing by the big tree.',
        'There were a few clouds high in the sky and the grass was very green.'
    ]
    stories,slots = [],[]
    for h,n,g,b,r in np.ndindex(12,8,2,2,2):
        source,dest = guide.ACTORS[2*n:2*n+2][::1-2*r]
        pos = (h+n+2*g+b)%4
        w = guide.OBJECTS[4*h+2*b+1]
        line = (f'At the park, {source} handed a little {w} to {dest} during their game today.' if not g else
                f'At the park, {dest} received a little {w} from {source} during their game today.')
        story = ' '.join(background[:pos]+[line]+background[pos:])
        stories.append(ids(story))
        slots.append(pos)
    y = np.array(stories,dtype='<u2')
    pieces = list(vocab)+[f' {i}xy'.encode() for i in range(len(vocab),10000)]
    freq = np.full(10000,40000)
    freq[vocab[b' red']] = 120
    freq[vocab[b' Lily']] = 8000
    return dict(x=x,y=y,rows=np.arange(len(y)),slots=np.array(slots),words=guide.vocabulary(pieces),
                pieces=[s.hex() for s in pieces],freq=freq.tolist())


def fake_trace(source,method):
    k = list(guide.WRITERS).index(method)
    words = {bytes.fromhex(v):i for i,v in enumerate(source['pieces'])}
    x = np.repeat(source['x'][None],17,0)
    y = np.repeat(source['y'][None],17,0)
    name,color,ball = [int(np.flatnonzero(x[0,0]==words[w])[0]) for w in [b' Lily',b' red',b' ball']]
    x[1:4,::8,name] = words[b' Ben']
    x[2:,::8,ball] = words[b' dog']
    x[3:,::8,color] = words[(' '+['blue','green','yellow','black','white'][k]).encode()]
    # Row 2 remains exact. Other rows cycle, keep changing or merge.
    x[1::2,2::8,color] = words[b' green']
    x[1:,3::8,ball] = 5000+np.arange(16)[:,None]
    x[1:,4::8,ball] = 2
    x[1:,5::8] = x[0,6::8]
    x[1:,7::8,ball] = 3
    # Both handoffs initially parse. One then loses an object and reverses roles.
    y[1:,0,11] = words[b' red']
    y[2,0,8] = 0
    y[3:,0,[4,10]] = y[0,0,[10,4]]
    y[1::2,2:4] = y[0,[3,2]]
    y[1:,5] = y[0,4]
    y[1:,8,16*source['slots'][8]+5] = 0
    y[1:,10,16*source['slots'][10]+8] = words[b' rock']
    first = np.zeros_like(x[0],dtype='u1')
    for t in range(1,17):
        first[(first==0)&(x[t]!=x[0])] = t
    recurrence = guide.cycles(x)
    flags = guide.handoffs(y,source['slots'],source['words'])
    wire = np.zeros((16,len(x[0]),guide.WRITERS[method][1]),dtype='u1')
    # Opaque fixture packets. Preserve exact equalities and the two source merges.
    wire[:,:,:96] = np.concatenate([x[:-1,:,:47],x[:-1,:,-1:]],axis=2).view('u1')
    return dict(x=x,event=y,first=first,recurrence=recurrence,fields=flags,wire=wire,
                donor=np.roll(x[-1],1024,axis=0),row_correct=(x[1:]==x[0]).sum(2))


def fixture(root,edges=True,batch=False):
    def write(path,value):
        path.write_text(json.dumps(value,sort_keys=True,allow_nan=False))
        return guide.digest(path)

    def finish(folder,settings,data):
        data = dict(**data,setup=write(folder/'setup.json',settings))
        write(folder/'scores.json',data)
        return write(folder/'verified.json',data)

    def save(name,fields):
        file = f305/(name+'.npz')
        np.savez_compressed(file,**fields)
        return guide.digest(file)

    f257,f305 = [guide.root_path(root,root if batch else None,n) for n in (257,305)]
    for folder in [f257,f305]:
        folder.mkdir(parents=True,exist_ok=True)
    s = fake_panel()
    stream = np.zeros((2048,768),dtype='<u2')
    stream[:,:64] = s['x']
    stream.tofile(f257/'report.bin')
    pieces = write(f257/'pieces.json',s['pieces'])
    fpin = finish(f257,dict(artifacts={'pieces.json':pieces}),dict(decision='success',splits=dict(
        train=dict(frequencies=s['freq'],tokens=sum(s['freq'])),
        report=dict(sha=guide.digest(f257/'report.bin')))))
    bits = ((s['x'][...,None]>>np.arange(13,-1,-1))&1).reshape(2048,-1)
    panel = dict(ids=s['x'],event_ids=s['y'],event_rows=s['rows'],event_slots=s['slots'],
                 packed14=np.packbits(bits,axis=1),names=np.array(s['words']['names']))
    groups = guide.strata(s['x'],s['freq'],s['words']['names'])
    setup = dict(f257=fpin,include_edges=edges,writers={},
                 panel={k:sha256(np.ascontiguousarray(v)).hexdigest() for k,v in panel.items()},
                 groups={k:dict(count=int(v.sum()),rows=int(v.any(1).sum())) for k,v in groups.items()})
    names = [k for k in guide.WRITERS if k!='Edges' or edges]
    scores = dict(raw=dict(panel=save('panel',panel)),arms={},paired={},writers=setup['writers'],
                  groups=setup['groups'],include_edges=edges)
    for k in names:
        n,width,_ = guide.WRITERS[k]
        setup['writers'][k] = dict(study=n,width=width,stopped=False,steps=10000)
        a = fake_trace(s,k)
        scores['raw'][k] = save(k,a)
        p = scores['arms'][k] = guide.summarize(a['x'],a['event'],a['wire'],a['first'],a['recurrence'],a['fields'],groups)
        p['width'] = width
        p['intervals'] = {}
        for metric in ('net','damage'):
            value = p['passes']['16'][metric]
            p['intervals'][metric] = dict(delta=value,ci95=[value-.001,value+.001])
        p.update(guide.qualify(p))
    scores['decision'] = scores['arms']['Mean']['decision']
    for a,b in [(k,'Mean') for k in names if k!='Mean']+([('Edges','Hybrid')] if edges else []):
        scores['paired'][a+'-'+b] = {k:dict(delta=0.,ci95=[0.,0.]) for k in ('accuracy','damage')}
    return finish(f305,setup,scores)


def unpack(trace):
    counts = np.frombuffer(b64decode(trace['counts']),dtype='<u2')
    b = np.frombuffer(b64decode(trace['edits']),dtype='u1').reshape(-1,3)
    return counts,b@[1,256,65536]


def decoding(base,packed):
    counts,events = unpack(packed)
    assert sum(counts.tolist())==len(events)
    row = np.repeat(np.arange(len(base)),counts)
    out = np.repeat(base[None],17,axis=0)
    for r in range(16):
        out[r+1] = out[r]
        use = events>>20==r
        out[r+1,row[use],(events[use]>>14)&63] = events[use]&16383
    return out


class PageParser(HTMLParser):
    def __init__(self,body):
        self.labels = []
        self.links = []
        super().__init__()
        self.feed(body)

    def handle_starttag(self,tag,attrs):
        attr = dict(attrs)
        if 'id' in attr and attr['id']:
            self.labels.append(attr['id'])
        if 'href' in attr:
            self.links.append(attr['href'])


class TestRewrite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.pin = fixture(cls.root)
        cls.out = cls.root/'build'/'rewrite.html'
        cls.src = guide.root_path(cls.root,None,305)
        cls.page = guide.collect(cls.root,cls.pin)

    def test_case_recounts(self):
        main = self.page['stats']['Mean']
        last = main['passes']['16']
        self.assertEqual(last['cycles'],dict(correct_fixed=512,wrong_fixed=1024,cycle=256,unresolved=256))
        self.assertEqual(last['diversity']['merged_sources'],512)
        self.assertEqual(last['event']['merged'],1)
        self.assertEqual(last['event']['reversed'],2)
        self.assertEqual(last['event']['invalid'],1)
        self.assertEqual(last['event']['pair_survival']['count'],379)
        self.assertEqual(last['event']['pairs'],380)
        self.assertEqual(last['event']['survival']['count'],762)
        self.assertEqual(last['damage'],2/8/64)
        self.assertEqual(last['lost'],512)
        self.assertEqual(last['recovered'],512)
        self.assertEqual(main['passes']['2']['event']['roles_only'],766)
        self.assertEqual(main['passes']['1']['event']['survival']['initial'],763)
        self.assertEqual(self.page['examples'],dict(stride=1,stories=2048,pairs=384))

    def test_masks_and_repeats(self):
        source = fake_panel()
        a = fake_trace(source,'Mean')
        eq(a['recurrence'][:8],[[4,1],[0,1],[0,2],[-1,0],[1,1],[1,1],[0,1],[1,1]])
        data = json.loads(self.page['payload'])
        flags = np.frombuffer(b64decode(data['readers']['Mean']['storyMask']),dtype='<u2')
        by_row = [{k for i,k in enumerate(guide.STORY_CASES) if int(v)&(1<<i)} for v in flags[:5]]
        self.assertEqual(by_row,[{'all','late','return','locked','names','rare'},{'all','same'},
                                 {'all','return','cycle','rare'},{'all','open'},{'all','locked'}])
        x = np.arange(5,dtype='u2').reshape(-1,1,1)
        x[1,0,0] = 0
        with self.assertRaisesRegex(ValueError,'deterministic'):
            guide.cycles(x)

    def test_sparse_replay(self):
        source = fake_panel()
        a = fake_trace(source,'Mean')
        data = json.loads(self.page['payload'])
        out = data['readers']['Mean']
        for kind,key in [('stories','x'),('pairs','event')]:
            restored = decoding(a[key][0],out[kind])
            eq(restored,a[key])

    def test_edit_boundaries(self):
        x = np.zeros((17,3,64),dtype='u2')
        x[1:,0] = 9999
        x[-1,1,-1] = 9980
        for steps in [x,x*0,np.random.default_rng(1).integers(0,10000,x.shape,dtype='u2')]:
            eq(decoding(steps[0],guide.edits(steps)),steps)
        x[-1,-1,-1] = 10000
        with self.assertRaises(ValueError):
            guide.edits(x)

    def test_deterministic_sampling(self):
        source = fake_panel()
        a = fake_trace(source,'Mean')
        masks = guide.strata(source['x'],source['freq'],source['words']['names'])
        flags = guide.case_masks(a['first'],a['recurrence'],a['x'],masks,a['event'],a['fields'])
        args = (source,{'Mean':(a['x'],a['event'])},{'Mean':flags})
        blob,examples = guide.payload(*args,cap=440000)
        self.assertLess(len(blob),440001)
        self.assertGreater(examples['stride'],1)
        self.assertEqual(guide.payload(*args,cap=440000)[0],blob)
        decoded = json.loads(blob)
        ix = decoded['rows']
        self.assertTrue({0,1,2,3}<=set(ix))
        eq(decoding(a['x'][0,ix],decoded['readers']['Mean']['stories']),a['x'][:,ix])
        with self.assertRaisesRegex(ValueError,'space'):
            guide.payload(*args,cap=5)

    def test_cli_and_links(self):
        guide.main(['--data',str(self.root),'--pin',self.pin,'-o',str(self.out)])
        body = self.out.read_text()
        self.assertLess(self.out.stat().st_size,6000000)
        self.assertEqual(body,guide.html(self.page,self.out.parent))
        parser = PageParser(body)
        self.assertEqual(len(parser.labels),len(set(parser.labels)))
        self.assertIn('index.html',parser.links)
        self.assertTrue({'story','handoff','readers','evidence'}<=set(parser.labels))
        for url in parser.links:
            if url!='index.html' and not url.startswith('#'):
                self.assertTrue((self.out.parent/url).is_file())
        self.assertNotIn('invalid()',body)
        self.assertNotIn('http:',body)
        self.assertNotIn('https:',body)
        self.assertIn('Content-Security-Policy',body)
        with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
            guide.main(['--data',str(self.root),'--pin',self.pin,'-o','index.html'])

    def test_tampering(self):
        with self.assertRaisesRegex(ValueError,'SHA-256'):
            guide.collect(self.root,'0'*64)
        with self.assertRaisesRegex(ValueError,'SHA-256'):
            guide.collect(self.root,'bad')
        for path in (self.src/'Mean.npz',self.src/'panel.npz',
                     guide.root_path(self.root,None,257)/'pieces.json'):
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                guide.check(path,'0'*64)
        record = guide.load(self.src/'verified.json')
        meta = guide.load(self.src/'setup.json')
        panel = guide.source(self.src,guide.root_path(self.root,None,257),record,meta)
        groups = guide.strata(panel['x'],panel['freq'],panel['words']['names'])
        record['arms']['Mean']['passes']['16']['cycles']['wrong_fixed'] += 1
        with self.assertRaisesRegex(ValueError,'wrong_fixed'):
            guide.traces(self.src,record,'Mean',panel,groups)

    def test_timed_out_optional(self):
        with tempfile.TemporaryDirectory() as tmp:
            trust = fixture(Path(tmp),edges=False,batch=True)
            result = guide.collect('.',trust,batch=tmp)
            self.assertNotIn('Edges',result['stats'])
            self.assertIn('F298 Edges had no verified archive',guide.html(result,tmp))

    def test_gate_boundaries(self):
        base = dict(passes={'16':dict(damage=.01,token=.95,net=0.)},dominant=.05,donor=.65,
                    intervals=dict(damage=dict(delta=.01,ci95=[0.,.01]),net=dict(delta=0.,ci95=[0.,0.])))
        self.assertEqual(guide.qualify(base)['decision'],'success')
        base['intervals']['damage']['ci95'][1] = .011
        self.assertEqual(guide.qualify(base)['decision'],'inconclusive')
        base['dominant'] = .06
        self.assertEqual(guide.qualify(base)['decision'],'negative')

    @unittest.skipUnless(os.getenv('F305_PIN'),'Supply F305_PIN to check a verified local archive')
    def test_verified_input(self):
        root = os.getenv('SUBWORD_DATA',str(Path.home()/'data/research'))
        page = guide.collect(root,os.environ['F305_PIN'],batch=os.getenv('SUBWORD_BATCH'))
        text = guide.html(page,root)
        self.assertLess(len(text.encode()),6000000)
        self.assertEqual(page['pins'][305],os.environ['F305_PIN'].lower())


if __name__=='__main__':
    unittest.main()

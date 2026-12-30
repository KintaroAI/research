"""Offline tests for the shared-writer Stories chapter. No inference."""
from base64 import b64decode
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import subword_guide as ui
import subword_natural_guide as stories
import subword_reader_guide as guide
from test_subword_guide import AuditPage, dump
from test_subword_natural_guide import labels, decision


def wire(n):
    v = np.zeros((n,2,256),dtype='<f2')
    v[:,:,0] = 1.
    return v.view('u1').reshape(n,1024)


def fixture(base,n,name):
    q = np.arange(64,dtype='<u2').reshape(1,4,16)
    p = np.arange(256,dtype='<u2').reshape(1,4,64)
    panel = labels()
    panel.update(views={},decodes={},q=stories.packed(q,'<u2'),p=stories.packed(p,'<u2'))
    sim = np.zeros((1,4,4))
    summary,raw = decision(sim,panel)
    raw.update(sim=sim,root=sim,qp=q.reshape(4,16).copy(),pp=p.reshape(4,64).copy())
    raw['qp'][1] = 111
    raw['pp'][0] = 999
    detail = {}
    for mode,size in [('four',4),('two',2)]:
        for d,field in enumerate(('passage','query')):
            idx = raw[mode+'_votes'][:,d].argmax(2)
            raw[mode+'_'+field] = raw[field[0]+'p'][idx]
        point = lambda value:dict(estimate=value,forward=value,backward=value)
        detail[mode] = dict(available=point(.75),joint=point(.75/size))
    val = {}
    for k in ('qwire','pwire','qroot','proot'):
        val[k] = wire(1024 if k.startswith('q') else 256)
        raw[k] = wire(4)
    hashes = {}
    for label,bank in [(name+'-hard',raw),(name+'-val',val)]:
        f = base/(label+'.npz')
        np.savez_compressed(f,**bank)
        hashes[label] = ui.digest(f)
    view = dict(detail=detail,key=summary)
    study = dict(raw=hashes,views=dict(hard={name:view}),roots=dict(hard={name:summary}))
    page = dict(studies={n:study},evidence={n:dict(path=base)},notices=[],
                natural=dict(gallery=dict(hard=panel)))
    return page,panel


def retention():
    ref = np.arange(2048*64,dtype='i4').reshape(-1,64)%9000
    data = dict(ids=ref,old=wire(2048),new=wire(2048))
    scores,positions = {},{}
    for i,key in enumerate(guide.PAIRS):
        y = ref.copy()
        y[:,:i] = 9999
        if key.startswith('donor_'):
            y = np.roll(data[key[6:]],1024,axis=0)
        hit = y==ref
        data[key] = y
        scores[key] = dict(token=hit.mean(),leaf=hit.reshape(-1,8).all(1).mean(),exact=hit.all(1).mean())
        positions[key] = hit.mean(0)
    return data,ref,dict(positions={'Test':positions},recall={'Test':scores})


def example_study(n):
    """Small schema fixture for either study while its real archive is absent."""
    point = dict(estimate=.5,ci95=[.4,.6])
    key = dict(four=point,two=point,exact_two=point)
    view = dict(key=key,detail=dict(two=dict(joint=point)))
    verdict = dict(search=False,retention=True)
    step = dict(accuracy=dict(token=.75))
    if n==289:
        step['old'] = dict(token=.85)
    names = guide.FITS[n]
    scores = {k:dict(token=.5,exact=.4,leaf=.1) for k in guide.PAIRS}
    history = dict(history={t:step for t in guide.TIMES})
    delta = dict(fixed=dict(two=point),trigram=dict(two=point),unprotected=dict(two=point))
    return dict(views={s:{k:view for k in names} for s in ('hard','random')},
                roots=dict(hard={k:key for k in names}),recall={k:scores for k in names},
                paired=dict(hard={k:delta for k in names}),training={k:history for k in names},
                verdicts={k:verdict for k in names},**verdict)


class TestAdapted(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def render(self,page):
        src = stories.html(page,self.base)
        parser = AuditPage()
        parser.feed(src)
        data = parser.check(self,self.base)
        for bad in ('<img src="bad">','fetch(','.innerHTML','eval('):
            self.assertNotIn(bad,src)
        return src,data

    def test_pending_opt_in(self):
        root = self.base/'289/001_preserve'
        root.mkdir(parents=True)
        dump(root/'scores.json',dict(secret='unfinished-choices'))
        for combined in (True,False):
            src,data = self.render(stories.collect(batch=self.base,readers=True,combined=combined))
            self.assertIn('id="f289"',src)
            self.assertIn('id="retention"',src)
            self.assertNotIn('unfinished-choices',src)
            self.assertEqual(data['readers'],dict(cases={},keys=[]))
            src,data = self.render(stories.collect(batch=self.base,combined=combined))
            self.assertNotIn('id="retention"',src)
            self.assertNotIn('readers',data)

    def test_partial_sets_and_fractional_readout(self):
        for n,names in guide.FITS.items():
            for name in names:
                page,panel = fixture(self.base,n,name)
                label = f'F{n} · {name}'
                guide.gallery(page,n,name,label)
                self.assertEqual(set(panel['views']),{label,label+' · root'})
                self.assertEqual(panel['views'][label]['stats']['two'],'50.00%')
                self.assertTrue(panel['views'][label]['frozen'])
                source = np.frombuffer(b64decode(panel['decodes'][label]['p']),dtype='<u2')
                self.assertTrue((source[:64]==999).all())
                self.assertEqual(panel['views'][label+' · root']['writer'],label)
                path = self.base/(name+'-hard.npz')
                path.unlink()
                panel['views'].clear()
                guide.gallery(page,n,name,label)
                self.assertEqual(panel['views'],{})
                path.write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'SHA-256'):
                    guide.gallery(page,n,name,label)

    def test_changed_joint_or_wire_rejected(self):
        page,panel = fixture(self.base,289,'Both')
        page['studies'][289]['views']['hard']['Both']['detail']['two']['joint']['estimate'] = .6
        with self.assertRaisesRegex(ValueError,'Joint search'):
            guide.gallery(page,289,'Both','test')
        broken = wire(4)
        broken[0].fill(0)
        with self.assertRaisesRegex(ValueError,'norm'):
            guide.vectors(broken,4)

    def test_fresh_and_stored(self):
        data,ref,study = retention()
        rows,base = guide.checked_examples(data,ref,study,'Test')
        np.testing.assert_array_equal(base,ref)
        for k in guide.PAIRS:
            observed = np.frombuffer(b64decode(rows[k]),dtype='<u2').reshape(-1,64)
            np.testing.assert_array_equal(observed,data[k][list(ui.BLOCKS)])
        data['donor_nn'][0,5] += 1
        with self.assertRaisesRegex(ValueError,'Donor'):
            guide.checked_examples(data,ref,study,'Test')

    def test_static_half_batches(self):
        for studies in ((284,),(289,),(284,289)):
            page = stories.collect(batch=self.base,readers=True,examples=False)
            page['studies'].update({n:example_study(n) for n in studies})
            page['readers'] = guide.prepare(page,None)
            src,payload = self.render(page)
            self.assertEqual(len(payload['readers']['keys']),sum(len(guide.FITS[n]) for n in studies))
            self.assertEqual('F289 · Both' in src,289 in studies)
            self.assertEqual('F284 · Shift' in src,284 in studies)

    @unittest.skipUnless(os.environ.get('SUBWORD_BATCH'),'optional real gallery test')
    def test_verified_gallery(self):
        batch = Path(os.environ['SUBWORD_BATCH'])
        page = stories.collect(batch=batch,depth=True,readers=True)
        src,data = self.render(page)
        self.assertIn('id="storage"',src)
        self.assertIn('id="retention"',src)
        for n,name,label in guide.methods(page):
            self.assertIn(label,data['readers']['cases'])
            self.assertEqual(set(data['readers']['cases'][label]),set(guide.PAIRS))
            for split,panel in data['natural']['gallery'].items():
                self.assertIn(label,panel['views'])
                self.assertIn(label+' · root',panel['views'])
                self.assertEqual(panel['views'][label]['writer'],label)
                with np.load(page['evidence'][n]['path']/(name+'-'+split+'.npz')) as raw:
                    self.assertEqual(b64decode(panel['decodes'][label]['p']),raw['pp'].astype('<u2').tobytes())
        brief = stories.collect(batch=batch,readers=True,examples=False)
        src,data = self.render(brief)
        self.assertNotIn('id="reader-row"',src)
        self.assertEqual(data['readers']['cases'],{})


if __name__=='__main__':
    unittest.main()

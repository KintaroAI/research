"""Optional browser tests. Synthetic data never feed any of the studies.

Run with SUBWORD_BATCH to check the staged examples against their verified records.
"""
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import subword_followups as more
import subword_guide as guide
from test_subword_guide import AuditPage, bundle, dump, fixture


def save(path, **arrays):
    np.savez_compressed(path,**arrays)
    return guide.digest(path)


def roots(base):
    pins=fixture(base)
    full=np.full((2048,64),10,dtype='u2')    # fixture()'s clean depth-three prediction
    def packet(path,width,pred):
        return save(path,pred=pred,wire=np.zeros((2048,width),dtype='u1'))

    p=base/'266/001_precision'
    p.mkdir(parents=True)
    raw,arms={},{}
    for model in ('Mean','Vector'):
        arms[model]={}
        for method in ('root','descent','tree'):
            for bits in (1,2,4,8,16):
                if method!='root' and bits==16:
                    continue
                key=method+str(bits)
                name=model+'-'+key+'.npz'
                pred=full if bits==16 else np.full_like(full,bits)
                raw[name]=packet(p/name,64*bits,pred)
                arms[model][key]=dict(bytes=64*bits,acc=.75,exact=.1)
    pins[266]=bundle(p,dict(raw=raw,arms=arms),dict(f263=pins[263]))

    p=base/'270/001_binary'
    p.mkdir(parents=True)
    arms,updates={},{}
    for i,name in enumerate(('Sign','Ramp','Two')):
        width=128 if i==2 else 64
        updates[name]=dict(raw=packet(p/(name+'.npz'),width,np.full_like(full,12+i)))
        arms[name]=dict(bytes=width,acc=.5,exact=.25,uncut=.55,shuffle=.01)
    pins[270]=bundle(p,dict(arms=arms,updates=updates),dict(f266=pins[266]))

    p=base/'272/001_categorical'
    p.mkdir(parents=True)
    arrays=dict(ids=np.ones((2048,64),dtype='i8'),
                pred=np.stack([np.full_like(full,20+d) for d in range(4)]))
    levels=[]
    for d in range(4):
        arrays[f'wire{d}']=np.zeros((2048*(8>>d),12),dtype='u1')
        for j in range(d):
            arrays[f'down{d}{j}']=np.ones_like(arrays[f'wire{j}'])
        levels.append(dict(acc=.75,exact=.10,donor=.05,expand={
            str(j):dict(symbol=.75,both=.10) for j in range(d)}))
    pins[272]=bundle(p,dict(raw=save(p/'results.npz',**arrays),levels=levels),dict(f264=pins[264]))
    p=base/'274/001_protected'
    p.mkdir(parents=True)
    pins[274]=bundle(p,dict(raw=save(p/'results.npz',**arrays),levels=levels),dict(f272=pins[272]))
    return pins


def galleries(base):
    # Orthogonal family IDs make each match unambiguous. All eight forms and both directions
    # have separate pieces, with a single matching family on the other side.
    p=base/'269/001_natural'
    p.mkdir(parents=True)
    bank=[b' '+s.encode() for s in more.FAMILIES]
    ids=np.tile(np.arange(8),(64,1)).reshape(-1,1).repeat(8,axis=1)
    report=[]
    for i in range(64):
        report.append([dict(marker=more.FAMILIES[j],doc=i*8+j,ids=ids[i*8+j].tolist(),
                       text=more.text(bank,ids[i*8+j])) for j in range(8)])
    raw={'panel':save(p/'panel.npz',ids=ids,intact=np.arange(512).reshape(64,2,4),strict=np.arange(40))}
    arms={}
    for name in more.MODELS:
        v=np.eye(4)[np.arange(512)%4][:,None,:]
        raw[name]=save(p/(name+'.npz'),decoded=ids,vectors=v,center=np.zeros((1,4)))
        message={k:dict(intact=dict(ties=0,episodes=[1.]*n)) for k,n in [('full',64),('strict',40)]}
        examples=[]
        for i in range(4):
            side=i%2
            start=4*(1-side)
            words=[r['text'] for r in report[i]]
            query=words[4*side+i]
            choices=words[start:start+4]
            examples.append(dict(query=query,decoded_query=query,correct=i,candidates=choices,
                                 decodes=choices,similarity=np.eye(4)[i].tolist(),nearest=[i],
                                 line=i+3,side='AB'[side]))
        arms[name]=dict(message=message,examples=examples)
    sources={268:(dict(report=report),{}),269:(dict(raw=raw,arms=arms),
                                        dict(panel=dict(strict_lines=list(range(3,43)))))}
    page=dict(evidence={269:dict(path=p)},notices=[])
    return page,sources,bank


class TestFollowups(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base=Path(temp.name)

    def render(self,page):
        text=guide.html(page,self.base)
        parsed=AuditPage()
        parsed.feed(text)
        payload=parsed.check(self,self.base)
        for marker in ('fetch(','.innerHTML','eval(','<img src="bad">','/* Follow-up widgets */'):
            self.assertNotIn(marker,text)
        return text,payload['more']

    def test_pending_chapters(self):
        p=self.base/'270/001_binary'
        p.mkdir(parents=True)
        dump(p/'setup.json',{})
        dump(p/'scores.json',dict(hidden='unverified answer'))
        page=guide.collect(batch=self.base,followups=True)
        text,data=self.render(page)
        self.assertIn('Awaiting verification',text)
        self.assertNotIn('unverified answer',text)
        self.assertIn('id="compact"',text)
        self.assertNotIn('id="compact-method"',text)
        self.assertFalse(any(data.values()))
        self.assertEqual(len(page['evidence']),16)
        self.assertNotIn('followups',guide.collect(batch=self.base))

    def test_replay_and_future(self):
        p=self.base/'llm-fundamentals/exp_00267'
        self.assertEqual(guide.folder(p.parent,None,267,{}),p/'replay')
        self.assertEqual(guide.folder(None,self.base,267,{}),self.base/'267/replay')
        self.assertEqual(guide.folder(None,None,267,{267:p/'manual'}),p/'manual')
        self.addCleanup(guide.SECTIONS.pop,280,None)
        guide.SECTIONS[280]=lambda d: ('New view','Safe data',['Arm','Score'],[['X',d['value']]])
        pin=bundle(self.base/'llm-fundamentals/exp_00280/001_later',dict(value='<sample>'))
        page=guide.collect(data=self.base,extras={280:'New study'},pins={280:pin},
                           followups=True,required=[280])
        text,_=self.render(page)
        self.assertIn('id="study-280"',text)
        self.assertIn('<td>&lt;sample&gt;</td>',text)
        self.assertIn('id="f280"',text)
        self.assertEqual(len(page['studies']),1)
        self.assertIn('href="#study-280"',text)

    def test_include_later_range(self):
        output=self.base/'guide.html'
        guide.main(['--batch',str(self.base),'--through','F280','--extra','279=Another study',
                    '-o',str(output)])
        text=output.read_text()
        self.assertIn('id="f280"',text)
        self.assertIn('Another study',text)
        self.assertIn('Predict ordinary story continuations',text)
        self.assertIn('0 of 24 verified',text)
        self.assertNotIn('id="f281"',text)
        with self.assertRaisesRegex(ValueError,'through'):
            guide.collect(batch=self.base,through=262)

    def test_rounded_binary_and_categorical(self):
        pins=roots(self.base)
        page=guide.collect(batch=self.base,followups=True,pins=pins)
        text,payload=self.render(page)
        compact=payload['compact']
        self.assertEqual(len(compact),7)
        self.assertIn('F274 · Protected',compact)
        self.assertEqual(compact['F266 · Mean']['options']['descent8']['bytes'],512)
        self.assertEqual(compact['F266 · Vector']['options']['tree2']['rows'][1]['ids'],[2]*64)
        self.assertEqual(len(compact['F266 · Vector']['options']),12)
        for name,width in [('Sign',64),('Ramp',64),('Two',128)]:
            self.assertEqual(compact['F270 · '+name]['options'][name]['bytes'],width)
        cat=compact['F272 · Categorical']['options']
        self.assertEqual(list(cat),['64 tokens','32 tokens','16 tokens','8 tokens'])
        for d in range(4):
            item=cat[str(8<<d)+' tokens']
            self.assertEqual(item['depth'],d)
            self.assertEqual(item['bytes'],12)
            self.assertEqual(len(item['rows']),len(guide.BLOCKS))
            self.assertEqual(item['rows'][0]['ids'],[20+d]*64)
            self.assertIn('75.00%',item['stats'][0])
        self.assertIn('id="compact-bits"',text)
        self.assertEqual(cat['8 tokens']['symbols'][0][0],[[0]*4,[0]*4])
        self.assertEqual(cat['64 tokens']['expanded']['0'][0][0],[[257]*4,[16]*4])
        self.assertIn('Both children',text)
        self.assertNotIn('id="compact-bits"',self.render(guide.collect(
            batch=self.base,pins=pins,followups=True,examples=False))[0])

    def test_root_missing_and_corrupt(self):
        pins=roots(self.base)
        folder=self.base/'266/001_precision'
        file=folder/'Mean-descent2.npz'
        file.unlink()
        page=guide.collect(batch=self.base,pins=pins,followups=True)
        self.assertNotIn('descent2',page['followups']['compact']['F266 · Mean']['options'])
        self.assertTrue(any(file.name in message for message in page['notices']))
        file.write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError,'Mean-descent2.npz SHA-256'):
            guide.collect(batch=self.base,pins=pins,followups=True)

    def test_gallery_both_directions(self):
        page,sources,bank=galleries(self.base)
        full=more.galleries(page,sources,bank)['F269 · Different stories']['full']
        self.assertEqual(full['methods']['Spread']['matrices'],[np.eye(4).tolist()]*64)
        self.assertEqual(full['strict'],list(range(3,43)))
        self.assertEqual(len(full['text']),64)
        self.assertIn(' pony',full['methods']['Vector']['decoded'][0][7])
        # The source for a natural panel may be absent. Fall back to the four JSON examples.
        fixed=more.galleries(page,sources,None)['F269 · Different stories']
        self.assertIsNone(fixed['full'])
        self.assertEqual(len(fixed['fixed']),4)
        self.assertEqual(fixed['fixed'][3]['methods']['Prior']['nearest'],[3])
        sources[269][0]['arms']['Mean']['message']['strict']['intact']['episodes'][0]=0.
        with self.assertRaisesRegex(ValueError,'published episodes'):
            more.galleries(page,sources,bank)

    def test_gallery_checks(self):
        page,sources,bank=galleries(self.base)
        src=sources[268][0]['report'][0][0]
        src['doc']=1
        with self.assertRaisesRegex(ValueError,'repeated'):
            more.galleries(page,sources,bank)
        src['doc']=0
        arm=sources[269][0]['arms']['Mean']['examples'][0]
        arm['nearest']=[1]
        with self.assertRaisesRegex(ValueError,'ranking'):
            more.galleries(page,sources,bank)
        arm['nearest']=[0]
        arm['query']='mismatched'
        with self.assertRaisesRegex(ValueError,'Different galleries'):
            more.galleries(page,sources,bank)

    def test_role_reversals_and_ties(self):
        source=np.zeros((528,8,2,8),dtype='i8')
        source[:,:,1,:]=1
        keys=np.zeros((8448,512),dtype='<f2')
        keys[:,0]=np.tile([1.,-1.],4224)
        directions=np.array([d for q,r,d in more.PAIRS])
        addresses=np.arange(528)[:,None]*16+np.array([r*2 for q,r,d in more.PAIRS])
        read=source.reshape(-1,8)
        file=self.base/'Vector.npz'
        def match(array,idx,vote):
            save(file,keys=array.view('u1'),text=np.zeros((2048,1024),dtype='u1'),address=idx,
                 votes=vote,opened=read[idx],forecast=source)
            return more.other_roles({'Vector':file},source,source,[b' alice',b' bob'])['bare']
        signed=match(keys,addresses+directions,np.tile(directions*2-1,(528,1)))
        for row in signed:
            self.assertEqual(row['keys']['Vector']['choice'],'same')
            self.assertEqual(row['keys']['Vector']['cos'],[1.,-1.])
            self.assertEqual(row['keys']['Vector']['opened'],row['correct'])
        ties=match(keys*0,addresses,np.zeros_like(addresses))
        for row in ties:
            self.assertEqual(row['keys']['Vector']['choice'],'tie')
            self.assertEqual(row['keys']['Vector']['opened'],' alice'*8)
        with self.assertRaisesRegex(ValueError,'address'):
            match(keys*0,addresses+1,np.zeros_like(addresses))

    @unittest.skipUnless(os.environ.get('SUBWORD_BATCH'),'optional staged archive check')
    def test_staged(self):
        page=guide.collect(batch=Path(os.environ['SUBWORD_BATCH']),followups=True,
                           extras={273:'Predict ordinary text',274:'Freeze the leaf'},
                           required=(257,260,263,265,266,267,268,269,271))
        text,data=self.render(page)
        self.assertIn('267/replay/verified.json',text)
        self.assertIn('38.30%',text)
        self.assertIn('25.59%',text)
        self.assertEqual(len(data['transfers']),7)
        pair=data['transfers']['F265 · Original test'][2]
        self.assertEqual(pair['query'],' Then Ben handed the pen to Sue.')
        self.assertEqual(pair['keys']['Consequence']['opened'],pair['correct'])
        self.assertEqual(pair['keys']['Order']['opened'],pair['reverse'])
        self.assertIn('Sue passed the pen',pair['keys']['Consequence']['forecast'])
        panel=data['galleries']['F269 · Different stories']['full']
        self.assertEqual(len(panel['text']),64)
        self.assertIn('clever cat',panel['text'][0][0])
        similarities=np.asarray(panel['methods']['Vector']['matrices'][0])
        self.assertEqual(similarities[0].argmax(),0)
        self.assertEqual(similarities[:,1].argmax(),2)
        self.assertEqual(len(panel['strict']),40)
        self.assertEqual(len(data['galleries']),4+int(273 in page['studies']))
        if 273 in page['studies']:
            gallery=data['galleries']['F273 · Predict next text']['fixed']
            self.assertEqual(len(gallery),4)
            self.assertEqual(set(gallery[0]['methods']),{'Raw','Future','Shift'})
            self.assertIn('56.92%',text)
            self.assertEqual(gallery[0]['methods']['Future']['nearest'],[2])
        self.assertEqual(len(data['compact']['F266 · Vector']['options']),12)
        for key,label in [(270,'F270 · Ramp'),(272,'F272 · Categorical'),(274,'F274 · Protected')]:
            if key in page['studies']:
                self.assertIn(label,data['compact'])
        if 272 in page['studies']:
            level=data['compact']['F272 · Categorical']['options']['64 tokens']
            with np.load(page['evidence'][272]['path']/'results.npz',allow_pickle=False) as raw:
                index=list(guide.BLOCKS)
                for j in range(4):
                    wire=raw['wire3' if j==3 else f'down3{j}']
                    sample=wire.reshape(2048,8>>j,4,3)[index].astype('i8')
                    v=sample @ [1,256,65536]
                    actual=level['symbols'] if j==3 else level['expanded'][str(j)]
                    self.assertEqual(actual,np.stack((v%4096,v//4096),axis=2).tolist())


if __name__=='__main__':
    unittest.main()

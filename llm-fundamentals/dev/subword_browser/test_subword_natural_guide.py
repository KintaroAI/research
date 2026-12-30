"""Checks for the natural story guide. No model imports or inference."""
from base64 import b64decode
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import subword_guide as ui
import subword_natural_guide as natural
from test_subword_guide import AuditPage, bundle, dump


def decision(matrix,labels):
    """Tiny loop over the two directions independent of the viewer's vectorized check."""
    n=len(matrix)
    results={}
    raw={}
    for name in (('four','two','exact_two') if labels['rival'][0][0]>=0 else ('four',)):
        votes=np.zeros((n,2,4,4))
        hit=[[],[]]
        strict=ties=0
        episodes=[]; counts=[]
        for i in range(n):
            wins=[]
            for direction in (0,1):
                truth=labels['truth'][i]
                rival=labels['rival'][i]
                for row in range(4):
                    right=truth[row] if not direction else truth.index(row)
                    exact=labels['exact'][i][row if not direction else right]
                    if name=='exact_two' and not exact:
                        continue
                    if name=='four':
                        choices=range(4)
                    else:
                        other=rival[row] if not direction else rival.index(row)
                        choices=[right,other]
                    score=lambda k: matrix[i,row,k] if not direction else matrix[i,k,row]
                    best=max(map(score,choices))
                    leaders=[k for k in choices if score(k)>=best-1e-9]
                    for k in leaders:
                        votes[i,direction,row,k]=1/len(leaders)
                    credit=votes[i,direction,row,right]
                    hit[direction].append(credit)
                    strict+=int(credit==1)
                    ties+=int(len(leaders)>1)
                    wins.append(credit)
            episodes.append(sum(wins)/max(1,len(wins)))
            counts.append(len(wins))
        if sum(counts):
            results[name]=dict(estimate=float(np.mean(hit)),counts=counts,episodes=episodes,
                  strict=strict,ties=ties,queries=sum(counts),forward=float(np.mean(hit[0])),
                  backward=float(np.mean(hit[1])))
        if name!='exact_two':
            raw[name+'_votes']=votes
    return results,raw


def labels():
    return natural.panel_labels(np.array([[2,0,3,1]]),np.array([[0,2,1,3]]),
                                np.array([[True,True,False,False]]))


def fixture(base):
    p=base/'257/001_corpus'
    p.mkdir(parents=True)
    bank=[f' Word{i}'.encode() for i in range(10000)]
    bank[0]=b'</script><img src="bad">'
    bytefile=dump(p/'pieces.json',[word.hex() for word in bank])
    h257=bundle(p,{},dict(vocab=10000,artifacts={'pieces.json':bytefile}))
    p=base/'278/001_expanded'
    p.mkdir(parents=True)
    x,y,lexical,counts,records={},{},{},{},{}
    for split in ('hard','random'):
        q=np.arange(4).reshape(1,4,1).repeat(16,2)
        psg=np.array([1,3,0,2]).reshape(1,4,1).repeat(64,2)
        truth=np.array(labels()['truth'])
        rival=np.array(labels()['rival'])
        exact=np.array(labels()['exact'])
        if split=='random':
            rival[:]=-1
            exact[:]=False
        case=natural.panel_labels(truth,rival,exact)
        x[split+'_queries']=q
        x[split+'_passages']=psg
        y.update({split+'_'+k:np.asarray(case[k]) for k in ('truth','rival','exact')})
        result=decision(natural.trigrams(q,psg,bank),case)[0]
        lexical[split]={key:result for key in ('trigram','stem_count','word','weighted_id','content_count')}
        counts[split]=1
        records[split]=[dict(rows=[dict(shared=['</script><img src="bad">'])]*4)]
    raw={}
    for file,values in (('inputs.npz',x),('labels.npz',y)):
        np.savez_compressed(p/file,**values)
        raw[file]=ui.digest(p/file)
    h278=bundle(p,dict(raw=raw,lexical=lexical,records=records,counts=counts),dict(f257=h257))
    return {257:h257,278:h278}


class NaturalGuide(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base=Path(tmp.name)

    def render(self,page):
        text=natural.html(page,self.base)
        parsed=AuditPage()
        parsed.feed(text)
        payload=parsed.check(self,self.base)
        for unsafe in ('<img src="bad">','fetch(','.innerHTML','eval('):
            self.assertNotIn(unsafe,text)
        return text,payload['natural']

    def test_missing_pending_and_extra(self):
        path=self.base/'283/001_bridge'
        path.mkdir(parents=True)
        dump(path/'scores.json',dict(hidden='unverified output'))
        pin=bundle(self.base/'284/001_adapt',dict(gain=.5))
        self.addCleanup(ui.SECTIONS.pop,284,None)
        ui.SECTIONS[284]=lambda d: ('Another comparison','Note',['Model','Gain'],[['Adapter',d['gain']]])
        page=natural.collect(batch=self.base,pins={284:pin},through=286)
        text,data=self.render(page)
        self.assertIn('Awaiting verification',text)
        self.assertIn('id="f286"',text)
        self.assertIn('id="study-284"',text)
        self.assertNotIn('unverified output',text)
        self.assertNotIn('id="problem"',text)
        self.assertFalse(data['gallery'])
        with self.assertRaisesRegex(ValueError,'Required studies'):
            natural.collect(batch=self.base,required=[283])

    def test_labels_and_ids(self):
        a=labels()
        self.assertEqual(a['truth'],[[2,0,3,1]])
        for rival,exact in [([0,0,1,3],[True]*4),([2,0,3,1],[True]*4),([-1]*4,[True]*4),
                            ([0,2,1,3],[True,False,False,False])]:
            with self.assertRaises(ValueError):
                natural.panel_labels(np.array(a['truth']),np.array([rival]),np.array([exact]))
        with self.assertRaisesRegex(ValueError,'text IDs'):
            natural.packet_ids(np.array([1,10000]),(2,))
        wire=natural.packet_ids(np.array([0,255,256,9999],dtype='>u2'),(4,))
        self.assertEqual(b64decode(wire),b'\0\0\xff\0\0\1\x0f\x27')

    def test_directional_votes(self):
        case=labels()
        # Include a near tie on the matched alternatives, and a different winner in the full gallery.
        matrix=np.array([[[1.,2.,1.+.5e-9,0.],[1.,2.,3.,4.],[5.,6.,7.,8.],[2.,0.,3.,4.]]])
        record,_=decision(matrix,case)
        actual=natural.recount(matrix,case,record)
        for k in ('four','two','exact_two'):
            self.assertEqual(actual[k],ui.pct(record[k]['estimate']))
        self.assertGreater(record['two']['ties'],0)
        with self.assertRaisesRegex(ValueError,'Ranking'):
            natural.recount(matrix.transpose(0,2,1),case,record)
        record['exact_two']['counts'][0]+=1
        with self.assertRaisesRegex(ValueError,'exact_two'):
            natural.recount(matrix,case,record)
        matrix[0,0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'Invalid query scores'):
            natural.recount(matrix,case,record)

    def test_real_child_address(self):
        q=np.eye(4,512,dtype='<f2')
        children=np.tile(q,(4,1))
        sources=dict(qwire=q.view('u1'),predicted=children.view('u1'),Open=np.ones((1,4,4)),
                     OpenAvg=np.full((1,4,4),.25))
        cal={k:np.zeros((1024,1024),dtype='u1') for k in ('qwire','predicted')}
        top=natural.highlight(sources,cal,'Open',1)
        self.assertEqual(top.tolist(),[[[i]*4 for i in range(4)]])
        sources['OpenAvg'][0,0,0]=.11
        with self.assertRaisesRegex(ValueError,'Child similarities'):
            natural.highlight(sources,cal,'Open',1)

    def test_projected_keys_verify_the_open_address(self):
        case=labels()
        matrix=np.array([[[1.,2.,1.,0.],[1.,2.,3.,4.],[5.,6.,7.,8.],[2.,0.,3.,4.]]])
        _,raw=decision(matrix,case)
        decoded={k:np.arange(4*w).reshape(1,4,w) for k,w in [('query',16),('passage',64)]}
        for kind in ('two','four'):
            votes=raw[kind+'_votes']
            for d,field in enumerate(('passage','query')):
                raw[kind+'_'+field]=decoded[field][0,votes[:,d].argmax(2)]
        natural.readout_check(raw,matrix,case,decoded)
        raw['two_query'][0,0,0]+=1
        with self.assertRaisesRegex(ValueError,'opened text'):
            natural.readout_check(raw,matrix,case,decoded)
        raw['four_votes'][0,0,0]=.5
        with self.assertRaisesRegex(ValueError,'Stored votes'):
            natural.readout_check(raw,matrix,case,decoded)

    def test_new_projection_can_supply_its_own_reader(self):
        case=labels()
        case.update(views={},decodes={})
        matrix=np.array([[[1.,2.,1.,0.],[1.,2.,3.,4.],[5.,6.,7.,8.],[2.,0.,3.,4.]]])
        report,raw=decision(matrix,case)
        raw.update(sim=matrix,qp=np.arange(64).reshape(4,16),pp=np.arange(256).reshape(4,64))
        for kind in ('two','four'):
            for d,key in enumerate(('passage','query')):
                raw[kind+'_'+key]=raw[key[0]+'p'][raw[kind+'_votes'][:,d].argmax(2)]
        file=self.base/'Synopsis-hard.npz'
        np.savez_compressed(file,**raw)
        study=dict(raw={'Synopsis-hard':ui.digest(file)},views=dict(hard=dict(Synopsis=dict(key=report))))
        page=dict(studies={284:study},evidence={284:dict(path=self.base)},notices=[])
        natural.add_projected_key(page,case,284,'hard','Synopsis','Example training condition')
        view=case['views']['F284 · Synopsis']
        self.assertEqual(view['writer'],'F284 · Synopsis')
        self.assertEqual(b64decode(case['decodes'][view['writer']]['p']),raw['pp'].astype('<u2').tobytes())

    def test_minimal_viewer_and_archives(self):
        pins=fixture(self.base)
        page=natural.collect(batch=self.base,pins=pins)
        text,data=self.render(page)
        self.assertIn('id="problem"',text)
        self.assertIn('Character trigrams',data['gallery']['hard']['views'])
        self.assertEqual(len(data['bank']),10000)
        path=self.base/'278/001_expanded/inputs.npz'
        path.unlink()
        page=natural.collect(batch=self.base,pins=pins)
        self.assertFalse(page['natural']['gallery'])
        self.assertTrue(any('inputs.npz' in msg for msg in page['notices']))
        path.write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError,'SHA-256'):
            natural.collect(batch=self.base,pins=pins)
        page=natural.collect(batch=self.base,pins=pins,examples=False)
        self.assertFalse(page['natural']['gallery'])

    def test_new_view_hook(self):
        pins=fixture(self.base)
        pins[284]=bundle(self.base/'284/001_later',dict(note='New retrieval model'))
        def renderer(page,split,q,p,panel):
            self.assertIn(284,page['studies'])
            data=panel['views'][natural.LEXICAL]
            sims=np.frombuffer(b64decode(data['scores']),dtype='<f8').reshape(len(q),4,4)
            natural.add_view(panel,'New view',sims,page['studies'][278]['lexical'][split]['trigram'],
                             'Artificial format test')
        self.addCleanup(natural.LOADERS.pop,284,None)
        natural.LOADERS[284]=renderer
        text,data=self.render(natural.collect(batch=self.base,pins=pins,through=284))
        self.assertIn('New view',text)
        self.assertIn('New view',data['gallery']['hard']['views'])

    @unittest.skipUnless(os.environ.get('SUBWORD_BATCH'),'optional staged archive test')
    def test_staged_archives(self):
        base=Path(os.environ['SUBWORD_BATCH'])
        page=natural.collect(batch=base,combined=True,required=[275,276,277,278,281])
        text,data=self.render(page)
        hard,random=[data['gallery'][k] for k in natural.SPLITS]
        self.assertEqual([hard['n'],random['n']],[128,512])
        self.assertEqual(hard['truth'][0][0],1)
        self.assertEqual(hard['rival'][0][0],3)
        self.assertEqual(hard['views'][natural.PRIMARY]['stats']['two'],'53.42%')
        self.assertEqual(hard['views'][natural.LEXICAL]['stats']['two'],'61.04%')
        self.assertEqual(random['views'][natural.LEXICAL]['stats']['four'],'96.62%')
        self.assertEqual(len(data['adjacent']),4)
        self.assertEqual([r['batch'] for r in data['pairs']],[1,5,9,13])
        self.assertIn('75.98%',text)
        self.assertIn('98.85%',text)
        self.assertIn('267/replay/verified.json',text)
        self.assertIn('id="animals"',text)
        for split,panel in zip(natural.SPLITS,(hard,random),strict=True):
            for writer in natural.ROOTS:
                path=page['evidence'][276]['path']/(writer+'-'+split+'.npz')
                with np.load(path,allow_pickle=False) as raw:
                    for k in ('Open','Root','Stored','Unpacked'):
                        wire=panel['views'][writer+' · '+k]['scores']
                        self.assertEqual(b64decode(wire),raw[k].astype('<f8').tobytes())
                    for k in ('q','p'):
                        self.assertEqual(b64decode(panel['decodes'][writer][k]),raw[k+'p'].astype('<u2').tobytes())
        if 283 in page['studies']:
            self.assertIn('F283 · Synopsis',hard['views'])
            self.assertEqual(hard['views']['F283 · Next']['writer'],'Mean')
            self.assertEqual(hard['views']['F283 · Synopsis']['stats']['two'],'59.67%')
            self.assertIn('34.08%',text)


if __name__=='__main__':
    unittest.main()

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

    def test_pooled_coverage_and_decisions(self):
        rows=[dict(pair=['Ben','Max'],first=100,target=903,gap=800,report_row=i) for i in range(256)]
        doc=dict(rows=rows,pilot=[{}],widths=[[[2,4,8]]*3 for _ in rows]+[None])
        cases=g.pooled_cases(doc)
        self.assertEqual(len(cases),256)
        self.assertEqual(cases[0],dict(names=['Ben','Max'],gap=800,width=2))
        doc['widths'][255][2]=[2,4,1]
        self.assertRaises(ValueError,g.pooled_cases,doc)
        doc['widths'][255][2]=[2,4,8]
        rows[91]['report_row']=90
        self.assertRaises(ValueError,g.pooled_cases,doc)
        # Same win count, different result on individual stories.
        r=names(256,2)
        mask=g.decisions(r,256)['mask']
        r['scores'][0],r['scores'][4]=r['scores'][4],r['scores'][0]
        self.assertEqual(mask[:5],'11000')
        self.assertEqual(g.decisions(r,256)['mask'][:5],'01001')
        self.assertRaises(ValueError,g.decisions,r,128)

    def test_precision_curve_separates_dtypes_and_denominators(self):
        records={a:dict(**names(128,85),text=dict(bpb=.76),fp32=dict(preference_flips=0))
                 for a in ('Dense','Recent','Key4')}
        clock={a:dict(speedup=1,low=.98,high=1.1,pool=2**23,peak=2**26,seconds=.08) for a in records}
        clock['Key4']['speedup']=1.04
        timing={str(2048<<i):dict(summary=clock) for i in range(5)}
        row=dict(records=records,timing=timing,paths=dict(matched=99,total=100))
        result=g.prefill(row,244)
        self.assertEqual(result['timing']['8192']['Key4'],dict(speed=1.04,mib=8,ms=80))
        self.assertEqual(result['paths'],[99,100])
        del timing['16384']
        self.assertRaises(ValueError,g.prefill,row,244)
        row['timing']=timing['8192']
        self.assertEqual(g.prefill(row,240)['timing']['8192']['Key4']['mib'],64)
        self.assertRaises(ValueError,g.prefill,row,245)
        clock['Dense']['speedup']=1.02
        self.assertRaises(ValueError,g.prefill,row,240)

    def test_gate_shares_use_eligible_heads(self):
        arms=('Base','Peak5','Peak','Peak25','Rotate','Key4')
        report=dict(summary={a:dict(n=128,both=101,js=.001,ordinary_share=.1,name_share=.2) for a in arms},
                    names={a:dict(queries=1696,opens=2,eligible=10,scores=names(128,101)['scores']) for a in arms},
                    passages=[{a:dict(queries=8191,eligible=n,opens=k) for a in arms} for n,k in [(3,0),(7,1)]])
        peak=g.gate(report)['Peak']
        self.assertEqual(peak,dict(wins=101,js=.001,ordinary=[1,10],name=[2,10]))
        # An unweighted average of passage shares would silently undercount the gate.
        report['summary']['Peak']['ordinary_share']=.5/7
        self.assertRaises(ValueError,g.gate,report)

    def test_coarse_matched_work(self):
        rows={a:dict(**names(256,136),cost=dict(heads=16384,queries=4096,first_heads=4096,
              contact=1024,ever=18,dots=16384000,padded=16777216))
              for a in ('Base','Key4','Shift4','Key32','Shift32')}
        key=g.coarse(rows)['Key4']
        self.assertEqual(key['dots'],1000)
        self.assertEqual(key['padded'],1024)
        self.assertEqual(key['contact'],.25)
        rows['Shift32']['cost']['padded']+=1
        self.assertRaises(ValueError,g.coarse,rows)

    def test_online_cache_and_trained_graph_have_different_memory_measures(self):
        quality=dict(changed=0,exceptions=1,counts=dict(kv=9<<20,archive=32<<20))
        timing=dict(relative=dict(Dense=1.15),us=177.)
        src={s:dict(quality=dict(Key4=quality),timing=dict(Key4=timing)) for s in g.STARTS}
        stream=g.extract(247,dict(results=src))['1461']['Key4']
        self.assertEqual((stream['live'],stream['archive'],stream['exceptions']),(9,32,1))
        records={a:dict(**names(256,184),text=dict(bpb=.76)) for a in ('Dense','Recent','Key4')}
        memory={a:dict(pool=256<<20,peak=299<<20) for a in records}
        clock={a:dict(speedup=1,low=.98,high=1.30,seconds=.13) for a in records}
        clock['Key4']['speedup']=1.26
        row=dict(records=records,memory=memory,timing=dict(summary=clock))
        result=g.prefill(row,248)
        self.assertEqual(result['timing']['8192']['Key4']['mib'],256)
        self.assertEqual(result['timing']['8192']['Key4']['range'],[.98,1.30])
        self.assertEqual(result['readers']['Key4']['wins'],184)

    def test_long_prompts_distinguish_blocked_from_zero_wins(self):
        eligible=dict(**names(128,64),median=1.,windows=[.8]*32,bpb=.8)
        miss=dict(**names(128,0),median=-1.,windows=[4.5]*32,bpb=4.5)
        both={s:dict(Dense=eligible,Recent=eligible,Key4=eligible) for s in g.STARTS}
        blocked={'1461':dict(Dense=miss),'1462':dict(Dense=eligible)}
        rows={'8192':dict(eligible=True,readers=both),
              '16384':dict(eligible=False,readers=blocked),'32768':dict(eligible=False,readers=blocked)}
        data=g.native_lengths(rows)
        self.assertEqual(data['1461']['16384']['Dense']['wins'],0)
        self.assertNotIn('Key4',data['1462']['16384'])
        blocked['1462']['Key4']=miss
        self.assertRaises(ValueError,g.native_lengths,rows)
        del blocked['1462']['Key4']
        rows['32768']['eligible']=True
        self.assertRaises(ValueError,g.native_lengths,rows)

    def test_schedule_matches_all_split_and_ranking_budgets(self):
        rows={arm:dict(**names(256,wins),cost=dict(heads=16,queries=4,splits=2048,dots=13824,
                 padded=14336,rank_inputs=96000,initial=512,complete=250))
              for arm,wins in [('Broad',199),('Late',182),('Even',189),('Reverse',2)]}
        rows['Broad']['vs']=dict(Late=dict(won=20,lost=3))
        out=g.split_order(rows)
        self.assertEqual((out['rank'],out['Broad']['initial'],out['Late']['wins']),(6000,32,182))
        for key in ('splits','rank_inputs','dots','padded'):
            rows['Even']['cost'][key]+=1
            self.assertRaises(ValueError,g.split_order,rows)
            rows['Even']['cost'][key]-=1

    def test_rescues_require_the_same_story(self):
        records={a:dict(**names(256,k),cost=dict(kept=paths)) for a,k,paths in
                 [('Base',1,0),('Key4',4,100),('Hit',3,20),('Miss',1,80),('Before',2,5),('BeforeOnly',1,4)]}
        study=dict(records=records,mechanism=dict(indices=[1,2,3],n=3,
                   sufficient=dict(n=2),necessary=dict(n=3),unique=2))
        result=g.hit_results(study)
        self.assertEqual(result['kept']['Hit'],2)
        self.assertEqual(result['hitShare'],.2)
        hit=records['Hit']['scores']
        hit[0],hit[3]=hit[3],hit[0]  # Same total, one more rescued pair.
        self.assertRaises(ValueError,g.hit_results,study)

    def test_path_interval_partition_and_digest(self):
        path=dict(start=16,end=24,depth=3,leaf=21,parts=[[16,20],[20,21],[21,22],[22,24]],
                  hit=True,before=True)
        self.assertEqual(g.trace_path(path,18,2,64),[16,24,21,True,True])
        self.assertRaises(ValueError,g.trace_path,path,24,2,64)  # End is exclusive.
        self.assertRaises(ValueError,g.trace_path,path,18,2,20)  # No future access.
        self.assertRaises(ValueError,g.trace_path,dict(path,leaf=22),18,2,64)
        self.assertRaises(ValueError,g.trace_path,dict(path,parts=path['parts'][:-1]),18,2,64)
        with TemporaryDirectory() as tmp:
            file=Path(tmp)/'traces.json'
            file.write_text('{}')
            self.assertRaisesRegex(ValueError,'unverified',g.read_traces,file,dict(traces='0'*64))

    def test_trace_spelling_labels_and_scores_are_bound(self):
        head=[dict(start=a,end=a+2,depth=1,leaf=a,parts=[[a,a+1],[a+1,a+2]],
                   hit=a in (12,14),before=a in (8,10)) for a in (8,10,12,14)]
        pair=['Lily','Lucy']
        records={a:names(1,1) for a in g.TRACE_ARMS}
        item=dict(index=0,pair=pair,query=815,target=816,first=12,gap=800,
                  presentations=[dict(spelling=n,heads=[head]*4) for n in pair],
                  scores={a:r['scores'][0] for a,r in records.items()})
        parsed=g.trace_example(item,records)
        self.assertEqual(parsed['choices'][1][10],[12,14,12,True,False])
        self.assertRaises(ValueError,g.trace_example,dict(item,pair=pair[::-1]),records)
        item['scores']['Hit']=names(1,0)['scores'][0]
        self.assertRaises(ValueError,g.trace_example,item,records)

    def test_blocked_positions_pin_setup_and_pilot_scores(self):
        good=dict(**names(8,8),median=1.,windows=[.75]*8,bpb=.75)
        bad=dict(**names(8,0),median=-.5,windows=[5.]*8,bpb=5.)
        long={a:bad for a in ('Native','Uniform','Selective','Wrap','Offset')}
        cases={s:{'8192':dict(Native=good),'16384':long,'32768':long} for s in g.STARTS}
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'252/001_position'
            folder.mkdir(parents=True)
            setup=folder/'setup.json'
            pilots=folder/'pilots.json'
            pilots.write_text(json.dumps(dict(choice=None,trials=cases)))
            setup.write_text(json.dumps(dict(decision='blocked',choice=None,pilots=g.digest(pilots))))
            self.assertRaises(ValueError,g.collect,root,batch=root)
            with patch.object(g,'POSITION_STOP',g.digest(setup)),patch.object(g,'POSITION_PILOTS',g.digest(pilots)):
                plots,source=g.collect(root,batch=root)
                self.assertEqual(plots[252]['1461']['16384']['Offset']['wins'],0)
                self.assertIn('Raw pilots',g.index(source,root))
                self.assertRaises(ValueError,g.collect,root,batch=root,required=[252])
                pilots.write_text('{}')
                self.assertRaises(ValueError,g.collect,root,batch=root)
            long['Uniform']=good
            self.assertRaisesRegex(ValueError,'qualified position repair',g.position_pilots,
                                   dict(choice=None,decision='blocked'),dict(choice=None,trials=cases))

    def test_family_uses_story_flips_and_matched_dots(self):
        reads={a:dict(**names(256,200),cost=dict(heads=4,split=512,dots=3616,padded=3720,rank=rank),
                      vs=dict(won=0,lost=0),delta=0.)
               for a,rank in [('Broad',25600),('Family',3700),('Wave',1280)]}
        reads['Wave']['cost']['split']=404
        out=g.descendant_queues(reads)
        self.assertEqual(out['Family']['rank'],925)
        self.assertEqual(out['Wave']['splits'],101)
        scores=reads['Family']['scores']
        scores[4],scores[201]=scores[201],scores[4]
        self.assertRaises(ValueError,g.descendant_queues,reads)
        reads['Family']['vs']=dict(won=1,lost=1)
        self.assertEqual(g.descendant_queues(reads)['Family']['changed'],2)
        reads['Family']['cost']['dots']+=1
        self.assertRaises(ValueError,g.descendant_queues,reads)

    def test_continuation_separates_original_and_extended_lengths(self):
        dense=dict(**names(128,3),windows=[2.5]*32,bpb=2.5)
        short=dict(windows=[.82]*32,bpb=.82,delta=.06)
        report=dict(eligible=False,readers={s:dict(Dense=dense) for s in g.STARTS},
                    vs_native={s:dict(bpb=-2.5) for s in g.STARTS},
                    short={s:dict(Key4=short,Dense=short,Recent=short) for s in g.STARTS})
        result=g.continuation(report)
        self.assertEqual(result['1461']['loss'],2.5)
        self.assertEqual(result['1461']['short']['Key4']['loss'],.82)
        report['readers']['1461']['Key4']=dense
        self.assertRaises(ValueError,g.continuation,report)

    def test_archived_values_keep_identity_and_rescue_denominators_separate(self):
        records={a:dict(**names(256,wins),correct_bits=(256-wins)/512,retained=max(0,wins-2))
                 for a,wins in [('Base',2),('Key4',5),('KeysOnly',4),('ValuesOnly',2),('Swap',1)]}
        r=dict(records=records,rescued=3,passed=False)
        out=g.archived_values(r)
        self.assertEqual(out['arms']['KeysOnly']['kept'],2)
        self.assertEqual(out['n'],3)
        records['KeysOnly']['retained']=3
        self.assertRaises(ValueError,g.archived_values,r)
        records['KeysOnly']['retained']=2
        scores=records['ValuesOnly']['scores']
        scores[0],scores[9]=scores[9],scores[0]
        self.assertRaisesRegex(ValueError,'identity',g.archived_values,r)

    def test_details_count_scales_and_both_flip_directions(self):
        records={a:dict(**names(256,n),correct_bits=(256-n)/512,retained=max(0,n-3),
                 vs=dict(Key4=dict(won=0,lost=5-n,cost=(5-n)/512)))
                 for a,n in [('Base',3),('Key4',5),('KeysOnly',4),('Detail32',5),('Detail8',5)]}
        # One gain and one loss leave the net win count and spelling cost unchanged.
        scores=records['Detail8']['scores']
        scores[0],scores[9]=scores[9],scores[0]
        records['Detail8']['vs']['Key4'].update(won=1,lost=1)
        heads=4*sum(8192>>depth for depth in range(1,7))
        storage=dict(children=512*heads,details=256*heads,codes=64*heads,scales=4*heads)
        row=dict(records=records,storage=storage,rescued=2,passed=True)
        result=g.value_details(row)['arms']
        self.assertEqual(result['Key4']['mib'],15.75)
        self.assertEqual(result['Detail8']['mib']/result['Key4']['mib'],68/512)
        self.assertEqual(result['Detail8']['won']+result['Detail8']['lost'],2)
        self.assertRaisesRegex(ValueError,'decision',g.value_details,dict(row,passed=False))
        self.assertRaisesRegex(ValueError,'sizes',g.value_details,dict(row,storage=dict(storage,scales=0)))
        records['Detail8']['vs']['Key4'].update(won=0,lost=0)
        self.assertRaisesRegex(ValueError,'contrast',g.value_details,row)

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
            self.assertIn('<article id="search"',page)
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

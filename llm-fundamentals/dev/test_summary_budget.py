"""F222. CPU only. Synthetic attention, invented spellings and random model weights."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import audit222 as audit
import summary_budget as study
import summary_detail as detail
import summary_history as old
import summary_query as q
from test_summary_detail import models, pair
from test_summary_history import sample


def archived(models,roots,rows,ids):
    """Create the small reference set using the previous selectors and readers."""
    views,recent,archive = detail.prompt(models,roots,ids,detail.layout(rows))
    tables = [q.probabilities(models[0],c,r)[0] for c,r in zip(views['Child'],recent,strict=True)]
    starts = np.stack([detail.addresses(a)['Rise4'] for a in tables])
    donor,groups = detail.transfer([r['cut'] for r in rows])
    loc = dict(ChildRise4=starts,ChildTransferRise4=starts[donor],
               Oracle4=np.stack([q.oracle(r['first'])['Oracle4'] for r in rows]))
    h = old.lower(models[0],ids)
    base = {}
    for k in study.KNOWN:
        loc.setdefault(k,np.zeros_like(starts))
        if k.startswith('Child'):
            prior = detail.memory(views['Root'],views['Raw'],loc[k],h)
        else:
            prior = q.get_history(k,views['Root'],archive,loc[k])
        z = q.logits(models[0],prior,h,rows)
        base[k] = old.score(z,ids,rows)
    return dict(signal=np.concatenate(tables,-1),donor=donor,groups=groups,
                anchors=loc,base=base,signals='synthetic')


def noisy(cuts):
    return np.random.default_rng(222).random((2,2,2,8,sum(cuts)))/max(cuts)


class Tests(unittest.TestCase):
    def test_disjoint_and_contiguous(self):
        study.fixtures()
        signals = np.zeros((2,2,2,8,128))
        # A strong isolated peak, two smaller nearby peaks, and a stale distractor.
        signals[:,:,:,0,4:8] = .2
        signals[:,:,1,1,124:] = .15
        signals[:,:,1,2,55:59] = .1
        signals[:,:,1,3,66:70] = .1
        many,one = study.select(signals)
        self.assertTrue((many[...,:3]==[124,55,66]).all())
        self.assertTrue((one==54).all())
        self.assertTrue((np.diff(np.sort(many),axis=-1)>=4).all())
        signals[0,0,0,0,0] = np.nan
        with self.assertRaises(AssertionError):
            study.select(signals)
        with self.assertRaises(AssertionError):
            study.select(np.zeros((2,2,2,8,64)))

    def test_nested_and_grouped(self):
        cuts = [128]*5+[192]*2+[256]*3+[320]*4
        donor,groups = detail.transfer(cuts)
        self.assertEqual(sum(len(g)==3 for g in groups),2)
        x = noisy(cuts)
        actual,opened = study.choose(x,cuts,donor)
        expected = audit.reconstruct(x,cuts,donor)
        self.assertEqual(len(actual),16)
        for k,p in actual.items():
            np.testing.assert_array_equal(p,expected[k])
        for b in study.BUDGETS:
            direct = opened[f'ChildRise{b}']
            self.assertEqual(direct.shape,(len(cuts),2,2,b))
            self.assertTrue((np.diff(direct,axis=-1)>0).all())
            np.testing.assert_array_equal(direct[donor],opened[f'ChildTransferRise{b}'])
            np.testing.assert_array_equal(opened[f'Early{b}'][0,0,0],np.arange(b))
        prior = [detail.addresses(v)['Rise4'] for v in np.split(x,np.cumsum(cuts)[:-1],axis=-1)]
        np.testing.assert_array_equal(actual['ChildRise4'][...,0],prior)
        for invalid in (np.arange(len(cuts)),np.roll(np.arange(len(cuts)),1)):
            with self.assertRaises(AssertionError):
                study.choose(x,cuts,invalid)
        damaged = actual['ChildRise8'].copy()
        damaged[0,...,0] = damaged[0,...,1]
        with self.assertRaises(AssertionError):
            study.expanded('ChildRise8',damaged,cuts)

    def test_exact_union_and_crossings(self):
        rows,x = sample()
        cuts = [r['cut'] for r in rows]
        h = torch.zeros(*x.shape,2)
        raw = [torch.arange(c*4).reshape(2,c,2).float()+1 for c in cuts]
        coarse = [-v for v in raw]
        starts = np.array([[[[12,16],[16,12]],[[12,16],[12,16]]],
                           [[[0,72],[8,20]],[[0,100],[200,4]]]],dtype='<u2')
        opened = study.expanded('ChildRise8',starts,cuts)
        placed = study.memory(coarse,raw,starts,4,h)
        alternative = study.memory(coarse,raw,starts,4,h,True)
        self.assertTrue(torch.equal(placed,alternative))
        for i,m,l in np.ndindex(2,2,2):
            mask = torch.from_numpy(np.isin(np.arange(cuts[i]),opened[i,m,l]))
            wanted = torch.where(mask[:,None],raw[i][m],coarse[i][m])
            self.assertTrue(torch.equal(placed[i,m,l,:cuts[i]],wanted))
            self.assertFalse(placed[i,m,l,cuts[i]:].any())
        won = np.ones(2,bool)
        values = dict(strict=won,matched=won,swapped=won,recent_strict=~won,
                      memory=np.ones(2),recent=np.zeros(2))
        info,coverage = study.describe(rows,values,opened)
        # "Tom" begins at 14. The T and o come from the first span, m from its neighbor.
        self.assertEqual(coverage.tolist(),[True,False])
        self.assertEqual(info['coverage']['strict_without_overlap'],1)
        self.assertEqual(info['coverage']['changes_with_recent'],2)
        self.assertEqual(info['subsets']['late']['all_four'],0)
        audit.check_locations(rows,starts,8,info,won)
        starts[0,0,0]=[12,15]
        with self.assertRaises(AssertionError):
            study.memory(coarse,raw,starts,4,h)
        starts[0,0,0]=[0,125]
        with self.assertRaises(AssertionError):
            study.memory(coarse,raw,starts,4,h)

    def test_costs(self):
        rows,x = sample()
        for name in study.ARMS:
            audit.check_cost(study.cost(name,rows),name,rows)
        c = {name:study.cost(name,rows) for name in study.ARMS}
        self.assertEqual(c['ChildRise4'],detail.cost('ChildRise4',rows))
        self.assertEqual(c['ChildTransferRise4'],detail.cost('ChildTransferRise4',rows))
        self.assertEqual(c['Early64']['read_bytes'],q.cost('Early64',rows)['read_bytes'])
        self.assertEqual(c['Early16']['read_bytes'],1024*(3+16)+2)
        self.assertEqual(c['Window16']['read_bytes'],1024*(3+24+16)+2)
        self.assertEqual(c['ChildRise16']['read_bytes']-c['Window16']['read_bytes'],6)
        self.assertEqual(c['ChildRise64']['start_comparisons'],16*(192-4))
        self.assertEqual(c['Early64']['start_comparisons'],0)
        protocol = study.protocol(rows,x.size(-1))
        audit.check_protocol(protocol,rows,x.size(-1))
        self.assertEqual(protocol['exact_reload_bytes'],2*4*388*1024)
        self.assertEqual(protocol['address_bytes'],2*4*68*2)
        protocol['address_bytes']-=2
        with self.assertRaises(AssertionError):
            audit.check_protocol(protocol,rows,x.size(-1))

    def test_status_and_lost_wins(self):
        n = 41
        _,groups = detail.transfer([128]*n)
        vals = {k:dict(strict=np.zeros(n,bool),memory=np.zeros(n)) for k in study.ARMS+('Oracle4',)}
        complete = {k:np.zeros(n,bool) for k in study.ARMS}
        vals['Oracle4']['strict'][:40] = True
        vals['Oracle4']['memory'][:] = 5
        vals['ChildRise4']['strict'][24:35] = True
        main = vals['ChildRise16']
        main['strict'][:32] = True
        main['memory'][:] = 4
        def check(expected):
            result = study.decision(vals,complete,groups)
            self.assertEqual(result['decision'],expected)
            audit.check_decision(result,groups,{k:v['strict'] for k,v in vals.items()},complete,
                                 {k:np.median(v['memory']) for k,v in vals.items()})
            return result
        result = check('success')
        self.assertTrue(result['checks']['ChildRise16']['practical'])
        self.assertEqual(len(result['contrasts']),18)
        movement = result['contrasts']['ChildRise16-ChildRise4']['strict']
        self.assertEqual((movement['won'],movement['lost'],movement['shared']),(24,3,8))
        main['memory'][:] = 3.99
        self.assertFalse(check('success')['checks']['ChildRise16']['practical'])
        main['strict'][31] = False
        self.assertFalse(check('success')['checks']['ChildRise16']['count'])
        vals['Early16']['strict'][:30] = True
        check('inconclusive')
        vals['Early16']['strict'][30] = True
        check('negative')
        vals['Early16']['strict'][:] = False
        vals['ChildTransferRise16']['strict'][:] = True
        check('negative')

    @torch.no_grad()
    def test_archived_controls_and_complete_cycle(self):
        source,roots = models()
        rows,ids = pair()
        saved = archived(source,roots,rows,ids)
        held,obs = study.admission_checks(source,roots,rows,ids,saved)
        self.assertEqual(held,{k:int(old.metrics(v)['strict'].sum()) for k,v in saved['base'].items()})
        self.assertEqual(obs['max','suffix'],(0.,2))
        self.assertEqual(obs['errors','sets'],(0,128))
        self.assertEqual(obs['errors','addresses'],(0,16))
        self.assertEqual(obs['max','reference'][1],112)
        changed = ids.clone()
        for i,r in enumerate(rows):
            changed[i,...,r['target']:] = 255-ids[i,...,r['target']:]
        views,local,_ = detail.prompt(source,roots,changed,detail.layout(rows))
        sig = np.concatenate([q.probabilities(source[0],p,v)[0] for p,v in
                              zip(views['Child'],local,strict=True)],-1)
        np.testing.assert_array_equal(sig,saved['signal'])
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            folder = Path(tmp)
            record = study.evaluate(folder,source,roots,rows,ids,saved,False)
            replay = study.evaluate(folder,source,roots,rows,ids,saved,True)
            self.assertEqual(json.loads(json.dumps(record,allow_nan=False)),replay)
            def verify(obj):
                audit.inspect_bundle(folder,obj,rows,saved['base'],saved['signal'],saved['donor'],
                                     width=ids.size(-1),verbose=False)
            verify(record)
            wrong = deepcopy(record)
            wrong['contrasts']['ChildRise16-ChildRise4']['strict']['lost'] += 1
            with self.assertRaises(AssertionError):
                verify(wrong)
            with (folder/'ChildRise16.npz').open('ab') as f:
                f.write(b'changed')
            with self.assertRaises(AssertionError):
                verify(record)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()

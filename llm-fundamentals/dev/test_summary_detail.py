"""F218. Synthetic CPU-only tests with random weights and invented prompts."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import audit218 as audit
import latent_codec
import story_normalized
import summary_detail as detail
import summary_history as old
import summary_query as query
from test_summary_history import sample


def models():
    torch.random.default_generator.manual_seed(218)
    reader = story_normalized.Reader('Dense').eval()
    stats = torch.randn(256),torch.tensor(1.5)
    source = reader,latent_codec.init('Ordered'),None,*stats
    return source,{k:(latent_codec.init(k,seed=218),stats) for k in old.root.KINDS}


def pair():
    """Two same-cut examples at a common width, retaining unequal word lengths."""
    rows = old.prepare([dict(pair=['Tom','Max'],first=0,target=260,gap=257),
                        dict(pair=['Lily','Lucy'],first=48,target=308,gap=256)])
    x = np.random.default_rng(218).integers(0,256,(2,1,1,320),dtype='u1')
    x = np.broadcast_to(x,(2,2,2,320)).copy()
    for i,row in enumerate(rows):
        for j,name in enumerate(row['pair']):
            a,b = row['first'],row['target']
            v = np.frombuffer(name.encode(),'u1')
            x[i,j,:,a:a+len(v)] = v
            x[i,:,j,b:b+len(v)] = v
    return rows,torch.from_numpy(x)


def prior(source,roots,rows,ids):
    """F204 itself on invented prompts, without any stored scores."""
    estimate,local,raw = query.prompt(source,roots,ids,rows)
    tables = [query.probabilities(source[0],a,b)[0] for a,b in zip(estimate,local,strict=True)]
    rng = np.random.default_rng(204)
    choices = [dict(query.addresses(p),**query.fixed(r['cut'],rng),**query.oracle(r['first']))
               for p,r in zip(tables,rows,strict=True)]
    h = old.lower(source[0],ids)
    answers,pos = {},{}
    for k in detail.BASE+detail.RULES:
        pos[k] = np.stack([v.get(k,np.zeros((2,2),'<u2')) for v in choices])
        states = query.get_history(k,estimate,raw,pos[k])
        answers[k] = old.score(query.logits(source[0],states,h,rows),ids,rows)
    child = dict(old.histories(source,roots,raw,rows))['Children']
    answers['Children'] = old.score(old.logits(source[0],child,h,rows),ids,rows)
    return answers,pos,np.concatenate(tables,-1)


class Tests(unittest.TestCase):
    def test_selection_and_transfer(self):
        detail.fixtures()
        cuts = [128]*5+[192]*2+[256]*3+[320]*4
        donor,groups = detail.transfer(cuts)
        expected,reference = audit.partners(cuts)
        np.testing.assert_array_equal(donor,expected)
        self.assertEqual(groups,reference)
        self.assertEqual(sum(len(g)==3 for g in groups),2)
        with self.assertRaises(AssertionError):
            detail.transfer([64,128,128])
        rng = np.random.default_rng(30)
        traces = {v:[rng.random((2,2,2,8,c))/c for c in cuts] for v in detail.VIEWS}
        positions = detail.choose(traces,donor)
        for name in detail.ARMS:
            view,method,transferred = detail.parts(name)
            ids = audit.reconstruct(np.concatenate(traces[view],-1),cuts)[method]
            np.testing.assert_array_equal(positions[name],ids[donor] if transferred else ids)
            for i,p in enumerate(positions[name]):
                self.assertLessEqual(int(p.max())+4,cuts[i])
        p = np.zeros((2,2,2,8,64))
        p[:,:,:,2,12:16] = .2
        starts = np.array([[1,2],[35,60]])
        for a,b in np.ndindex(2,2):
            s = starts[a,b]
            p[a,b,1,6,s:s+4] = .1
        result = detail.addresses(p)
        np.testing.assert_array_equal(result['Rise4'],starts)
        for k in ('Past4','Mass4'):
            self.assertTrue((result[k]==12).all())

    @torch.no_grad()
    def test_index_views_and_suffix(self):
        source,roots = models()
        rows,x = sample()
        with self.assertRaises(AssertionError):
            detail.prompt(source,roots,x,rows)
        layout = detail.layout(rows)
        views,recent,archive = detail.prompt(source,roots,x,layout)
        h = old.lower(source[0],x)
        ref = dict(old.histories(source,roots,old.earlier(h,rows),rows))
        altered = x.clone()
        for i,r in enumerate(rows):
            altered[i,...,r['target']:] = 255-x[i,...,r['target']:]
        other,late,_ = detail.prompt(source,roots,altered,layout)
        for i,r in enumerate(rows):
            c = r['cut']
            self.assertFalse(torch.equal(views['Child'][i],views['Root'][i]))
            self.assertFalse(torch.equal(views['Child'][i],views['Raw'][i]))
            for name,k in (('Root','Ordered'),('Child','Children'),('Raw','Raw')):
                v = views[name][i]
                self.assertTrue(torch.equal(v,ref[k][i,:,:c]))
                sig,err = query.probabilities(source[0],v,recent[i],check=True)
                self.assertLess(err,1e-5)
                shifted,_ = query.probabilities(source[0],other[name][i],late[i])
                np.testing.assert_array_equal(sig,shifted)
                original = query.addresses(sig)
                for key,starts in detail.addresses(sig).items():
                    np.testing.assert_array_equal(starts,original[key])
        self.assertTrue(torch.equal(archive,old.earlier(h,rows)))

    def test_one_answering_path(self):
        rows,x = sample()
        h = torch.zeros(*x.shape,3)
        starts = np.array([[[0,4],[124,47]],[[0,29],[160,252]]],dtype='<u2')
        estimate = [torch.zeros(2,r['cut'],3) for r in rows]
        raw = [torch.ones_like(v) for v in estimate]
        expected = detail.memory(estimate,raw,starts,h)
        self.assertEqual(int(expected.count_nonzero()),8*4*3)
        altered = [a.clone() for a in raw]
        for a in altered:
            a[:,70:79] = 123.
        self.assertTrue(torch.equal(expected,detail.memory(estimate,altered,starts,h,True)))
        altered[1][1,253] = 5.
        self.assertFalse(torch.equal(expected,detail.memory(estimate,altered,starts,h)))
        invalid = starts.copy()
        invalid[0,0,0] = 125
        with self.assertRaises(AssertionError):
            detail.memory(estimate,raw,invalid,h)
        arrays = {k:np.zeros((2,2,2,2)) for k in detail.ARMS}
        at = {k:starts for k in detail.ARMS}
        self.assertEqual(detail.same_answers(at,arrays),8*105)
        arrays['RawRise4'][1,0,0] = 4
        with self.assertRaises(AssertionError):
            detail.same_answers(at,arrays)

    def test_cost_and_coverage(self):
        rows,x = sample()
        for k in detail.ARMS:
            audit.check_cost(detail.cost(k,rows),k,rows)
        base,child,scan = (detail.cost(v+'Rise4',rows) for v in detail.VIEWS)
        self.assertEqual(base['read_bytes'],7170)
        self.assertEqual(child['read_bytes'],7170+24*1024)
        self.assertEqual(scan['read_bytes'],7170+192*1024)
        self.assertEqual(child['read_bytes'],detail.cost('ChildPast4',rows)['read_bytes'])
        self.assertEqual(base['storage_bytes'],scan['storage_bytes'])
        self.assertEqual(child['decoded_messages'],17*3)
        audit.check_protocol(detail.protocol(rows,448),rows,x.size(-1))
        starts = np.array([[[13,14],[15,11]],[[0,1],[2,3]]],'<u2')
        strict = np.ones(2,bool)
        values = dict(matched=strict,swapped=strict,strict=strict,recent_strict=~strict,
                      memory=np.ones(2),recent=np.zeros(2))
        metrics = detail.describe(rows,values,starts)
        self.assertEqual(metrics['coverage']['total'],2)
        self.assertEqual(metrics['coverage']['strict_without_overlap'],1)
        self.assertEqual(metrics['coverage']['strict_despite_miss'],2)
        audit.check_locations(rows,starts,metrics,strict)

    def test_thresholds(self):
        n = 16
        _,groups = detail.transfer([128]*n)
        values = {k:dict(strict=np.zeros(n,bool),memory=np.zeros(n)) for k in detail.ARMS+detail.BASE}
        full = {k:np.zeros(n,bool) for k in values}
        for k in ('ChildRise4','Oracle4'):
            values[k]['strict'][:] = True
            values[k]['memory'][:] = 1
            full[k][:] = True
        def verify(expected):
            result = detail.decision(values,full,groups)
            self.assertEqual(result['decision'],expected)
            audit.check_decision(result,groups,{k:v['strict'] for k,v in values.items()},full,
                                 {k:np.median(v['memory']) for k,v in values.items()})
        verify('success')
        full['ChildTransferRise4'][1:] = True
        verify('inconclusive')
        full['ChildTransferRise4'][:] = True
        verify('negative')

    @torch.no_grad()
    def test_complete_synthetic_roundtrip(self):
        rows,ids = pair()
        source,roots = models()
        reference = prior(source,roots,rows,ids)
        held,obs = detail.admission_checks(source,roots,rows,ids,reference)
        self.assertEqual(held,{k:int(old.metrics(v)['strict'].sum()) for k,v in reference[0].items()})
        self.assertEqual(obs['errors','addresses'],(0,24))
        self.assertEqual(obs['max','suffix'],(0.,2))
        self.assertLessEqual(obs['max','reference'][0],1e-6)
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            path = Path(tmp)
            results = detail.evaluate(path,source,roots,rows,ids,reference,False)
            replay = detail.evaluate(path,source,roots,rows,ids,reference,True)
            self.assertEqual(results,replay)
            audit.inspect_bundle(path,results,rows,*reference,width=ids.size(-1),verbose=False)


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()

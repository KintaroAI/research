"""F211 synthetic tests. No archived information or GPU use."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

import audit211
import menu_transfer as m
import story_normalized


def policy():
    return {'Static':['LongTilt','Time8','ShortSharp','LongMild']*4,
            'Tuned':['KeySharp','MassWide','BlendMild','ShortTilt']*4}


class MenuTests(unittest.TestCase):
    def test_schedule(self):
        g = m.geometry(8192)
        rng = np.random.default_rng(211)
        z = rng.normal(size=(4,*g['valid'].shape))
        z[:,::2] = 0.
        scores = torch.tensor(z)
        choices = m.menu.PROFILES+('Time8','ShortSharp','BlendSharp')
        for start in range(0,len(choices),4):
            names = choices[start:start+4]
            meta = m.compile_level(names,g,'cpu',None)
            counts = m.allocate(meta,scores).numpy()
            for h,k in enumerate(names):
                for j,ok in enumerate(g['valid']):
                    expected = audit211.profile(k,32<<g['depth'][ok],z[h,j,ok])
                    np.testing.assert_array_equal(counts[h,j,ok],expected)
                    self.assertTrue((counts[h,j,~ok]==8).all())
        self.assertEqual(m.profiles('Early',policy()),['ShortSharp']*8+['Time8']*8)

    def test_counts(self):
        for size in (256,1024,4096,8192,32768):
            g = m.geometry(size)
            probes,w,v,p,exact,eligible = audit211.structure(size)
            self.assertEqual(g['pads'],probes)
            np.testing.assert_array_equal(32<<g['depth'],w)
            np.testing.assert_array_equal(g['valid'],v)
            self.assertEqual(g['probes'].sum(),p)
            cost = m.accounting(size,'Time8',None)
            self.assertEqual(eligible,cost['eligible_bytes'])
            audit211.cost_check(cost,'Time8',size)
        self.assertLess(m.accounting(32768,'Time8',None)['rectangle_pairs'],
                        5*m.accounting(8192,'Time8',None)['rectangle_pairs'])
        with self.assertRaises(ValueError):
            m.geometry(3000)

    def test_packing(self):
        parts = torch.tensor([[[32,2,2,2,2,8,16,4,4]]])
        ids,offset = m.owner_index(parts)
        expected = torch.tensor([j for i,n in enumerate(parts[0,0]) for j in range(n)])
        torch.testing.assert_close(ids[0,0],torch.repeat_interleave(torch.arange(9),parts[0,0]))
        torch.testing.assert_close(offset[0,0],expected)

    def test_actual_head(self):
        torch.manual_seed(211)
        z = torch.randn(4096,4,3,64)
        for k in ('Early','Uniform','Tuned','RandomTuned'):
            meta = m.compile_plan(len(z),k,policy(),1461,'cpu')[0]
            self.assertLess(max(m.check_layer(z,meta)),1e-5)
            y = m.tiled(z,meta)
            if k=='Uniform':
                torch.testing.assert_close(y,m.old.baseline(z),rtol=0,atol=1e-6)
            alt = z.clone()
            alt[3217:] *= -1
            changed = m.tiled(alt,meta)
            torch.testing.assert_close(y[:3217],changed[:3217],rtol=0,atol=1e-6)
            self.assertGreater(float(abs(y[-1]-changed[-1]).max()),1e-4)

    def test_artifacts(self):
        torch.manual_seed(212)
        z = torch.randn(4096,4,3,64)
        with TemporaryDirectory() as folder:
            out = Path(folder)
            arm = 'RandomTuned'
            plans = m.compile_plan(len(z),arm,policy(),1462,'cpu')
            for p in plans:
                p['record'] = True
                m.tiled(z,p)
            trace = m.save_trace(out,1462,arm,plans,False)
            cost = m.accounting(len(z),arm,plans)
            record = dict(trace=trace,work=cost)
            audit211.cost_check(cost,arm,len(z))
            audit211.audit_trace(out/f'1462-{arm}-first.npz',record,arm,1462,policy(),len(z))

    @torch.inference_mode()
    def test_frozen(self):
        torch.manual_seed(213)
        model = story_normalized.Reader('Dense').eval()
        x = torch.randint(256,(1024,))
        baseline = m.old.forward(model,x,'Time8')
        # Short prefixes must decline reallocation even for a dynamic rule.
        plans = m.compile_plan(len(x),'Tuned',policy(),1461,'cpu')
        z = m.forward(model,x,'Tuned',plans)
        torch.testing.assert_close(z,baseline,rtol=0,atol=1e-5)
        self.assertLess(m.reader.check_score(z,x),1e-4)

    def test_decision(self):
        rows = lambda n:dict(rows=[[n,.2]]*32)
        arms = {k:rows(1.) for k in m.ARMS}
        previous = dict(arms=dict(Time16=rows(1.),Key=rows(.975)))
        self.assertFalse(m.decision(arms,previous)['passed'])
        arms['Full'],arms['Early'] = rows(.95),rows(.99)
        self.assertTrue(m.decision(arms,previous)['passed'])
        arms['Tuned'] = rows(.98)
        self.assertTrue(m.decision(arms,previous)['extra'])
        arms['RandomEarly'] = rows(.992)
        self.assertFalse(m.decision(arms,previous)['passed'])
        arms['RandomEarly'],arms['Full'] = rows(1.),rows(.93)
        self.assertFalse(m.decision(arms,previous)['passed'])


if __name__=='__main__':
    unittest.main()

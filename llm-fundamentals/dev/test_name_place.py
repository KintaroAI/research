import unittest
import numpy as np
import torch
import crossed
import name_place as study


def evidence(phase=96, late=110):
    def row(both):
        a=np.zeros((256,2,2))
        a[:both,0,0]=a[:both,1,1]=1
        a[128:]=a[:128]
        return dict(scores=a.tolist(),medium=dict(both=both),far=dict(both=both))
    return {f'{name}-{s}':dict(zip(study.VIEWS,map(row,[40,phase,late] if name=='Dense' else [5,10,80])))
            for s in study.old.SEEDS for name in ('Dense','Key')}


class Check(unittest.TestCase):
    @torch.inference_mode()
    def test_phase_exact(self):
        torch.manual_seed(123)
        device=torch.device('cpu')
        tokens=torch.randint(0,256,(1,256))
        for kind in ('Dense','Tree','Key'):
            m=study.old.op.Reader('Tree' if kind=='Key' else kind)
            if kind=='Key':
                study.pin.branch_tree.install(m,'Key')
            init=m(tokens)
            positions=crossed.sinusoid(256,device)[6144:6400]
            with study.place('Phase'):
                got=m(tokens)
            self.assertTrue(torch.equal(got,study.direct(m,tokens,positions)))
            self.assertGreater(float((init-got).abs().max()),.001)
            self.assertTrue(torch.equal(init,m(tokens)))

    def test_exception_restores(self):
        f=crossed.sinusoid
        with self.assertRaises(KeyError):
            with study.place('Phase'):
                raise KeyError()
        self.assertIs(crossed.sinusoid,f)
        with self.assertRaises(ValueError):
            with study.place('bad'):
                pass

    def test_gate(self):
        for phase,late,expected in ((96,110,'success'),(95,110,'negative'),(90,79,'inconclusive')):
            v=evidence(phase,late)
            c=study.contrasts(v)
            self.assertEqual(c['Dense-1461']['far']['Phase-Early']['won'],phase-40)
            self.assertEqual(c['Dense-1461']['far']['Late-Phase']['lost'],max(0,phase-late))
            self.assertEqual(study.judge(v,c)['decision'],expected)

    def test_net_gain_vs_overlap(self):
        v=evidence()
        q=v['Dense-1461']['Late']['scores']
        q[128:]=q[-18:]+q[128:-18]
        stats=study.contrasts(v)['Dense-1461']['far']
        self.assertEqual(stats['new_late'],88)
        self.assertEqual(stats['shared_rescues'],56)

    def test_both_required(self):
        v=evidence()
        v['Dense-1462']=evidence(91)['Dense-1462']
        j=study.judge(v,study.contrasts(v))
        self.assertEqual(j['decision'],'negative')
        self.assertFalse(j['starts']['1461']['key']['far'])

    def test_discrepancy(self):
        v=evidence()
        v['Key-1462']['Late']['far']['both']=0
        with self.assertRaises(AssertionError):
            study.contrasts(v)


if __name__=='__main__':
    unittest.main()

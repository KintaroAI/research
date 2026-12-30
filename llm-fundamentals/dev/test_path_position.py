"""F252. Guard fixed-capacity positions, pilot separation and one-rule selection."""
import unittest

import numpy as np
import torch

import crossed
import path_position as study


class Position(unittest.TestCase):
    def test_formula(self):
        for rule in ('Native',*study.RULES):
            native = crossed.sinusoid(256,'cpu')
            self.assertTrue(torch.equal(study.table(8192,rule,'cpu'),native[:8192]))
            for t in study.LONG:
                z = study.table(t,rule,'cpu')
                self.assertLess(study.formula(t,rule,z),.0001)
                if rule=='Wrap':
                    self.assertTrue(torch.equal(z[-8192:],native[:8192]))
                if rule=='Selective':
                    self.assertTrue(torch.equal(z[:,:2],native[:t,:2]))
                    u = study.table(t,'Uniform','cpu')
                    self.assertTrue(torch.equal(z[:,-2:],u[:,-2:]))
        with self.assertRaises(ValueError):
            study.table(4096,'Wrap','cpu')

    def test_patch(self):
        device = torch.device('cpu')
        saved = crossed.sinusoid
        model = crossed.Reader('Dense').eval()
        x = torch.zeros((1,64),dtype=torch.long)
        with torch.no_grad():
            original = model(x)
            with study.using(study.table(16384,'Native','cpu')[-8192:]):
                self.assertGreater(float((model(x)-original).abs().max()),0.)
            with study.using(study.table(16384,'Wrap','cpu')):
                self.assertTrue(torch.equal(model(x),original))
            self.assertIs(crossed.sinusoid,saved)
            self.assertEqual(crossed.sinusoid(256,device).shape,(32768,256))

    def test_suffix(self):
        report = np.random.default_rng(42).integers(256,size=952*8192+1,dtype='u1')
        y = study.passages(report,32768)
        self.assertEqual(y.shape,(8,32769))
        for t in (8192,16384):
            self.assertTrue(torch.equal(y[:,-t-1:],study.passages(report,t)))
        self.assertEqual(int(y[0,0]),report[920*8192])
        self.assertEqual(int(y[-1,-1]),report[952*8192])

    def test_choice(self):
        trials = {s:{str(t):{a:dict(both=4,median=1,bpb=1.) for a in study.RULES}
                       for t in study.LONG} for s in study.SEEDS}
        def choose(rule):
            self.assertEqual(study.selection(trials),rule)
        r = trials['1461']['16384']
        choose('Selective')
        r['Uniform']['bpb'] = .9
        choose('Uniform')
        r['Wrap']['both'] = 5
        choose('Wrap')
        r['Selective']['both'] = 3
        trials['1462']['32768']['Selective']['both'] = 8
        choose('Wrap')
        r['Wrap']['bpb'] = 1.001
        choose('Uniform')
        r['Uniform']['median'] = 0
        r['Selective']['both'] = 1
        choose(None)

    def test_full_gate(self):
        d = {s:dict(both=64,median=1.,bpb=.85) for s in study.SEEDS}
        refs = {s:dict(Dense=dict(bpb=.8)) for s in study.SEEDS}
        self.assertTrue(study.qualified(d,refs))
        d['1462']['bpb'] = .851
        self.assertFalse(study.qualified(d,refs))
        d['1462'].update(bpb=.8,both=63)
        self.assertFalse(study.qualified(d,refs))


if __name__=='__main__':
    unittest.main()

"""CPU tests for F265. Use known symbolic packets without fitting or invoking a model."""
from contextlib import nullcontext
from itertools import combinations,product
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import audit261
import audit265
import subword_consequence as run
import subword_events as events
import subword_return as world


def fake():
    names = events.PEOPLE+world.TRAIN+world.VALID
    words = set(names+events.OBJECTS+['Then','Later','the','passed'])
    words.update(x for frame in events.FRAMES for x in frame)
    pieces = tuple((' '+word).encode() for word in sorted(words))+(b'.',)

    def encode(text):
        return [pieces.index((' '+word).encode()) for word in text[:-1].split()]+[pieces.index(b'.')]

    def batch(text,add_special_tokens):
        assert not add_special_tokens
        return [SimpleNamespace(ids=encode(s)) for s in text]

    groups = [(a,b,o) for (a,b),o in product(combinations(events.PEOPLE,2),events.OBJECTS)][1:]
    p = events._assemble('report',groups,encode,pieces,{}, {})
    return p,world.assemble(groups,pieces,SimpleNamespace(encode_batch_fast=batch))


def packet(ids,only_first=False):
    """Represent each actor and the object, or deliberately forget the last two fields."""
    x = np.zeros((ids.size//8,2,256),'f4')
    first,obj,last = ids.reshape(-1,8).T[[1,4,6]]
    i = np.arange(len(x))
    x[i,0,first] = 1
    x[i,1,first if only_first else last] = 1
    if not only_first:
        x[i,0,obj] = .5
    x /= np.linalg.norm(x,axis=-1,keepdims=True)
    return x.astype('<f2').view('u1').reshape(-1,1024)


def known_text():
    center = np.zeros((2048,2,256),'<f2')
    center[:,:,255] = 1.
    return center.view('u1').reshape(-1,1024)


class Consequence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel,cls.records = fake()
        cls.bank = dict(text=known_text())
        for name,x in cls.records.items():
            cls.bank['report_'+name] = packet(x)
            cls.bank['report_'+name+'_read'] = x

    def test_truth_and_order(self):
        np.testing.assert_array_equal(self.records['Source'],self.panel.ids)
        result = world.known(self.bank,dict(report=self.records))
        assert result['oracle']['Order']['opposite_order']['half_credit'] == 0
        assert result['oracle']['Consequence']['all']['both_directions'] == 1
        damaged = self.records['Order'].copy()
        damaged[0,0] = damaged[0,0,::-1].copy()
        with self.assertRaises(AssertionError):
            world.check_groups(dict(self.records,Order=damaged))
        broken = self.bank['report_Consequence_read'].copy()
        broken[:6,0,0,1] = 0
        with self.assertRaises(AssertionError):
            world.known(dict(self.bank,report_Consequence_read=broken),dict(report=self.records))

    def test_addresses_and_ties(self):
        raw = world.raw_fields(self.bank['report_Consequence'],self.bank['text'])
        x = world.directions(raw)
        addresses,votes = world.addresses(x,x)
        self.assertTrue(np.all(votes == 2*events.D-1))
        source = self.panel.ids
        base = source.reshape(-1,8)
        a,b = base[addresses],base[addresses^1]
        checks = world.intervention(raw,source,a,b,b)
        capture = dict(opened=a,keys_opened=b,detail_opened=b)
        audit265.routing(raw['vectors'],raw['center'],capture,source,checks)
        self.assertEqual(checks['addresses_changed'],8432)
        with self.assertRaises(AssertionError):
            world.intervention(raw,source,a,b,a)
        arbitrary = np.zeros_like(x)
        ids,tied = world.addresses(arbitrary,arbitrary)
        self.assertFalse(np.any(ids%2))
        scores = world.grouped_hits(tied)
        for g in scores.values():
            self.assertEqual((g['strict'],g['half_credit'],g['tied']),(0,.5,1))

    def test_single_actor_is_insufficient(self):
        for one in (False,True):
            raw = world.raw_fields(packet(self.records['Consequence'],only_first=one),known_text())
            scores = world.shortcuts(self.panel,raw)
            self.assertTrue((run.prior.balance(raw)==1).all())
            self.assertEqual(scores['donor']['queries'],8000)
            self.assertEqual(scores['recipient']['half_credit'],1.)
            for role in ('donor','object'):
                self.assertEqual(scores[role]['half_credit'],.5 if one else 1.)
            if one:
                audit265.alternatives(self.panel,raw['vectors'],raw['center'],scores)

    def test_effect_and_decision(self):
        ordered,semantic = [world.raw_fields(self.bank['report_'+name],self.bank['text'])
                            for name in world.ARMS]
        delta = run.prior.balance(semantic)-run.prior.balance(ordered)
        paired = dict(zip(events.STRATA,events._confidence(self.panel,delta,5000,260),strict=True))
        self.assertEqual(paired,audit261.effects(self.panel.groups,delta))
        score = events.score(self.panel,semantic['vectors'],self.panel.ids,center=semantic['center'])
        audit265.audit260.independent(self.panel,semantic['vectors'],self.panel.ids,semantic['center'],score)
        self.assertTrue(run.passed(score,paired))
        paired['opposite_order']['estimate'] = .099
        self.assertFalse(run.passed(score,paired))
        paired['opposite_order'] = dict(estimate=.1,ci95=[0.,.2])
        self.assertFalse(run.passed(score,paired))

    def test_recount(self):
        # An eight-way set of source details has just two perfect predictive keys.
        # Detail retrieval must remain exact even when the keys merge paraphrases.
        k = 'Consequence'
        key, text = self.bank['report_'+k], self.bank['text']
        raw = world.raw_fields(key,text)
        z = world.directions(raw)
        ids,votes = world.addresses(z,z)
        archive = self.panel.ids.reshape(-1,8)
        opened,swapped = archive[ids],archive[ids^1]
        checks = world.intervention(raw,self.panel.ids,opened,swapped,swapped)
        flat = world.values(key)
        score = events.score(self.panel,raw['vectors'],self.panel.ids,center=raw['center'])
        n = len(np.unique(key,axis=0))
        self.assertEqual(n,2*len(self.panel.groups))
        diagnostics = dict(rank=run.audit259._rank(flat.reshape(-1,512)),
                           slots=[run.audit259._rank(flat[:,j]) for j in (0,1)],
                           unique=n,duplicates=len(key)-n,directional=world.grouped_hits(votes))
        future = self.records[k]
        packet = dict(keys=key,text=text,forecast=future,opened=opened,keys_opened=swapped,
                      detail_opened=swapped)
        history = {k:{'2000':dict(calibration=world.sha(text))}}
        forecast = {name:world.recovery(future,self.records[name]) for name in world.ARMS}
        data = dict(raw={k:'checked'},training=dict(history=history),arms={k:score},
                    diagnostics={k:diagnostics},interventions={k:checks},forecast={k:forecast},
                    shortcuts={k:world.shortcuts(self.panel,raw)})
        with patch.object(audit265,'digest',return_value='checked'), \
                patch.object(audit265.np,'load',return_value=nullcontext(packet)):
            found = audit265.arm(Path('.'),k,data,self.panel,self.bank,self.records)
        np.testing.assert_array_equal(found,np.ones_like(found))

    def test_order_stop_never_queries_report(self):
        # Validation-only replay must complete even with no report archive or targets.
        h = dict(Order={'500':dict(same_order=.79)})
        training = dict(steps=500,history=h)
        keys = {f'{k}_keys_500':known_text() for k in world.ARMS}
        with patch.object(run,'digest',return_value='checked'), \
                patch.object(run.np,'load',return_value=nullcontext(keys)), \
                patch.object(run.probe,'read',return_value=(None,np.zeros((2048,8),dtype='i8'))):
            data = run.evaluate(Path('.'),None,training,None,None,None,None,True)
        self.assertEqual(data['decision'],'inconclusive')
        self.assertNotIn('arms',data)
        self.assertEqual(set(data['validation_decodes']),set(world.ARMS))

    def test_schedule(self):
        order = world.schedule()
        self.assertEqual(order.shape,(2000,256))
        self.assertFalse(np.array_equal(order[:36],order[36:72]))
        for epoch in range(55):
            np.testing.assert_array_equal(np.sort(order[36*epoch:36*(epoch+1)].ravel()),np.arange(9216))

    @unittest.skipUnless('F257_CORPUS' in os.environ and 'F146_CACHE' in os.environ,'Makefile supplies F257 and F146')
    def test_actual_splits(self):
        f257,cache = Path(os.environ['F257_CORPUS']),Path(os.environ['F146_CACHE'])
        p = events.build(f257,cache)['report']
        _,meta = world.build(f257,cache,p)
        self.assertEqual(meta['rows'],dict(train=9216,validation=3072,report=4216))
        self.assertEqual(meta['pairs'],258)
        self.assertTrue(all(value == 0 for source in meta['overlap'].values()
                            for split in source.values() for value in split.values()))


if __name__ == '__main__':
    unittest.main()

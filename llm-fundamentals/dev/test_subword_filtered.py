"""F313. Synthetic panels, global exact bans, stopping, replay and independent recount."""
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import audit309
import audit313
import subword_categories as base
import subword_filtered as study
import test_subword_categories as earlier


def candidate_bank(root,tok):
    groups = {name:[] for name in base.SHARDS}
    cfg = dict(prior=[],excluded={},shards={})
    j = 0
    for w in base.WORDS:
        for p in (4,11):
            for _ in range(14):
                groups[base.SHARDS[j%3]].append(dict(story=tok.line(j,w,p)))
                j += 1
    for name,rows in groups.items():
        data = json.dumps(rows).encode()
        (root/name).write_bytes(data)
        cfg['shards'][name] = sha256(data).hexdigest()
    return cfg


def fake_archive(root,f309,tok,setup):
    markers,neutral = base.vocabulary(tok,tok.pieces)
    setup.update(markers=markers.tolist(),neutral=neutral)
    words,pos = base.schedule()
    pools = base.eligible(setup,tok,tok.pieces,markers)
    rows,support = base.select(pools,words,pos,neutral)
    panel = base.pack(rows,words,pos,markers,neutral,tok,tok.pieces)
    # Plant 25 distinct exact hits, one per marker/position. Two occur in both streams.
    indices = {}
    for j in [128,444,*range(768)]:
        r = rows.flat[j]
        indices.setdefault((r.word,r.pos),j)
        if len(indices) == 25:
            break
    initial = {rows.flat[j].ids for j in indices.values()}
    kept,_ = study.purge(pools,initial)
    update,_ = base.select(kept,words,pos,neutral)
    # One first-round replacement also occurs in training and requires a further round.
    old = {r.ids for r in rows.flat}
    replacement = next(r.ids for r in update.flat if r.ids not in old)
    train = np.full((26,32),9999,dtype='<u2')
    train[:,:16] = [*sorted(initial),replacement]
    train.tofile(root/'train.bin')
    passages = np.full((1040,256,64),9998,dtype='<u2')
    passages[0,0,:16] = rows.flat[128].ids
    passages[0,1,-16:] = rows.flat[444].ids
    dummy = np.full((1040,256,16),9997,dtype='<u2')
    np.savez_compressed(root/'pairs.npz',Passage=passages,Next=dummy,Synopsis=dummy)
    del passages,dummy
    raw = study.store_panel(f309/'panel.npz',panel,False)
    preview = study.store_bytes(f309/'review.txt',base.review(panel).encode('utf-8'),False)
    old_train = base.check_training(panel,root,root)
    assert old_train['F257']['hits'] == sorted(indices.values())
    assert old_train['Passage']['hits'] == [128,444]
    return panel,dict(raw=raw,review=preview,support=support,training=old_train,decision='negative')


class TestFiltered(unittest.TestCase):
    def test_controls(self):
        self.assertEqual(study.F309,audit313.PIN)
        self.assertGreaterEqual(study.controls(),4)

    def test_bad_indices_and_repeated_bans(self):
        ids = np.arange(32,dtype='<u2').reshape(2,16)
        for bad in (-1,2,1.5):
            with self.assertRaises(AssertionError):
                study.hit_rows(ids,dict(F257=dict(hits=[bad])))
        hits = study.hit_rows(ids,dict(F257=dict(hits=[1]),Next=dict(hits=[0,1])))
        self.assertEqual([v['row'] for v in hits],[0,1])
        with self.assertRaises(AssertionError):
            study.advance(3,hits,{tuple(ids[0])})
        with self.assertRaises(AssertionError):
            study.purge({}, {tuple(ids[1])})

    def test_limit_is_seven_replacements(self):
        banned = set()
        for i in range(8):
            hits = [dict(ids=[i]*16,row=i)]
            self.assertIsNone(study.advance(i,[],banned))
            nxt = study.advance(i,hits,banned)
            if i == 7:
                self.assertIsNone(nxt)
            else:
                self.assertEqual(len(nxt),i+1)
                self.assertTrue(banned<nxt)
                banned = nxt

    def test_synthetic_replay_and_audit(self):
        tok = earlier.FakeTokenizer()
        with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            root = Path(tmp)
            out,f309 = root/'out',root/'original'
            out.mkdir()
            f309.mkdir()
            cfg = candidate_bank(root,tok)
            with patch.object(base,'BASE',root),patch.object(base.holdout,'exclude',side_effect=lambda _:set()):
                panel,ref = fake_archive(root,f309,tok,cfg)
                # Bind an artificial archive and prior manifest. The real four sources
                # and F309 are never opened by this test.
                (root/'pieces.json').write_text(json.dumps([r.hex() for r in tok.pieces]))
                cfg.update(observations=base.observations(panel['markers']),code={})
                (f309/'setup.json').write_text(json.dumps(cfg))
                ref['setup'] = study.digest(f309/'setup.json')
                for file in ('scores.json','verified.json'):
                    (f309/file).write_text(json.dumps(ref))
                pin = study.digest(f309/'verified.json')
                spec = base.SPEC.with_name('00301-subword-filtered.json')
                with patch.object(base,'inputs',side_effect=lambda *a:dict(cfg)), \
                        patch.object(study,'F309',pin),patch.object(study,'SPEC',spec), \
                        patch.object(study,'Tokenizer',SimpleNamespace(from_file=lambda p:tok)):
                    for mode in ('preflight','run','verify'):
                        study.main(mode,out,root,root,root,root,f309)
                with patch.object(audit309,'bind',return_value=(cfg,ref)), \
                        patch.object(audit313,'PIN',pin),patch.object(audit313,'SPEC',spec):
                    _,_,scores = audit313.bind(out,f309,{})
                self.assertEqual(scores['decision'],'success')
                self.assertEqual(scores['rounds'],2)
                self.assertEqual([len(r['hits']) for r in scores['history']],[25,1,0])
                self.assertEqual([r['banned_before'] for r in scores['history']],[0,25,26])
                self.assertEqual([sum(r['removed']) for r in scores['history']],[0,25,26])
                self.assertTrue(scores['shared']['windows'] <= 743)
            panels = audit313.archives(f309,out,ref,scores)
            for p,r in zip(panels,scores['history'],strict=True):
                audit309.verify_layout(p,tok.pieces,cfg,dict(scores,support=r['support']))
            with patch.object(audit309,'BASE',root):
                audit313.sources(panels,cfg,tok,tok.pieces)
            actual = audit313.recount(panels,root,root)
            self.assertEqual(audit313.verify_history(panels,scores,actual),26)
            bad = deepcopy(scores)
            bad['history'][1]['hits'][0]['ids'][0] += 1
            with self.assertRaises(AssertionError):
                audit313.verify_history(panels,bad,actual)
            bad = deepcopy(scores)
            bad['history'][2]['removed'][0] += 1
            with self.assertRaises(AssertionError):
                audit313.verify_history(panels,bad,actual)
            (out/'round-01.npz').write_bytes(b'bad')
            with self.assertRaises(AssertionError):
                audit313.archives(f309,out,ref,scores)


def load_tests(loader,tests,pattern):
    tests.addTests(loader.loadTestsFromModule(earlier))
    return tests


if __name__ == '__main__':
    unittest.main()

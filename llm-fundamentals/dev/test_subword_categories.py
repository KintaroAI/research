"""F309. Synthetic data only, including a full-size miniature selection and rejection tests."""
from contextlib import redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import audit309 as audit
import subword_categories as cat


class FakeTokenizer:
    """Only the few artificial words in the test fixtures. No TinyStories files."""
    def __init__(self):
        vocab = [' '+w for w in cat.WORDS+('thing','the','it')]+['Start']
        vocab.extend(self.term(i) for i in range(900))
        vocab.extend(f'<unused{j}>' for j in range(10000-len(vocab)))
        self.tokens = {word:j for j,word in enumerate(vocab)}
        self.pieces = [w.encode() for w in vocab]

    @staticmethod
    def term(i):
        return ' x'+''.join(chr(97+i//(26**k)%26) for k in range(3))+'q'

    def encode(self,text):
        entries = list(re.finditer(' ?[a-zA-Z]+',text))
        ids = [self.tokens[m[0]] for m in entries]
        assert self.decode(ids)==text
        return SimpleNamespace(ids=ids,offsets=[m.span() for m in entries])

    def encode_batch(self,texts):
        return [self.encode(t) for t in texts]

    def decode(self,ids):
        return b''.join(self.pieces[t] for t in ids).decode()

    def line(self,i,w,p):
        words = [' it']*16
        words[0],words[p-1],words[p] = self.term(i),' the',' '+w
        return 'Start'+''.join(words)


class TestEligibility(unittest.TestCase):
    def test_controls(self):
        counts = cat.controls()
        self.assertGreaterEqual(counts['boundary'],4)
        self.assertGreaterEqual(counts['overlap'],3)
        self.assertEqual(counts['orders'],48)
        self.assertEqual(cat.ALL_FORMS,set(audit.WORDS+audit.PLURAL))
        self.assertEqual(cat.PREFIX,audit.PREFIX)
        self.assertEqual(cat.PRIOR,audit.PINS)

    def test_edges_and_context(self):
        line = "Mary found a car parked near the store"
        at = line.index(' car')
        self.assertTrue(cat.allowed(line,0,len(line),at,'car'))
        for i,j in [(1,len(line)),(0,len(line)-1)]:
            self.assertFalse(cat.allowed(line,i,j,at,'car'))
        for bad in ('Mary found a carport','Mary found a car-like toy',
                    "Mary found a car's wheels",'Mary found a  car','Mary found car wheels',
                    'Mary found a car in Zürich','Mary found a CAR','Mary saw a Car',
                    'Mary found a car2','the car and it was the only one'):
            self.assertFalse(cat.allowed(bad,0,len(bad),bad.lower().rfind(' car'),'car'),bad)
        for word in audit.WORDS+audit.PLURAL:
            sample = line+' and '+word.upper()
            self.assertFalse(cat.allowed(sample,0,len(sample),at,'car'))
            with self.assertRaises(AssertionError):
                audit.profile(sample,'car')
        for prefix in cat.PREFIX:
            sample = 'Mary liked '+prefix.upper()+' car.'
            self.assertTrue(cat.allowed(sample,0,len(sample),sample.index(' car'),'car'))
            self.assertEqual(audit.profile(sample,'car'),cat.context(sample))

    def test_wrong_offset_and_bytes(self):
        tok = FakeTokenizer()
        markers,neutral = cat.vocabulary(tok,tok.pieces)
        mid = int(markers[0,0])
        self.assertNotIn(neutral,markers)
        text = tok.line(0,'car',4)
        enc = tok.encode(text)
        def parse(pieces):
            return list(cat.windows(text,enc,{mid:'car'},pieces,tok,'demo',30,5))
        [r] = parse(tok.pieces)
        self.assertEqual((r.start,r.offset,r.pos,r.word),(1,5,4,'car'))
        corrupt = list(tok.pieces)
        corrupt[mid] = b' truck'
        self.assertFalse(parse(corrupt))
        enc.offsets[5] = (0,1)
        self.assertFalse(parse(tok.pieces))

    def test_stems_and_hidden_duplicate(self):
        for w in ('children','saw','gave','puppies','happy','happiest','tied','playing','knives','swimming'):
            self.assertEqual(cat.roots(w),audit.roots(w))
        self.assertTrue(cat.context(' Mary gave a cake') & cat.context(' He is giving the car away'))
        self.assertTrue(cat.context(' he played music') & cat.context(' they were playing chess'))
        a = np.arange(16)
        b = a.copy()
        a[4],b[4],a[11],b[11] = 1,70,70,2
        left = cat.Row('car',4,tuple(a),'','a',30,0,0,0)
        right = cat.Row('hat',11,tuple(b),'','b',30,1,0,0)
        self.assertEqual(left.masked(70),right.masked(70))

    def test_balanced_independent_orders(self):
        words,pos = cat.schedule()
        self.assertEqual(len({tuple(seq.flatten()) for seq in words.transpose(2,0,1)}),8)
        for k in range(8):
            for w in range(4):
                for p in (4,11):
                    self.assertEqual(int(((words[:,:,k]==w)&(pos[:,:,k]==p)).sum()),12)
        tampered = words.copy()
        tampered[0,0,0] = words[0,1,0]
        with self.assertRaises(AssertionError):
            cat.check_schedule(tampered,pos)
        with self.assertRaises(AssertionError):
            cat.check_schedule(words,pos[:,::-1])


class TestPanel(unittest.TestCase):
    def test_synthetic_gallery_round_trip(self):
        tok = FakeTokenizer()
        markers,neutral = cat.vocabulary(tok,tok.pieces)
        schedule,pos = cat.schedule()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = dict(shards={},excluded={},prior=[])
            banned = tok.line(890,'car',4)
            shards = {k:[dict(story=banned)] for k in cat.SHARDS}
            j = 0
            for w in cat.WORDS:
                for p in cat.POS:
                    for _ in range(13):
                        text = tok.line(j,w,p)
                        shards[cat.SHARDS[j%3]].append(dict(story=text))
                        j += 1
            shards[cat.SHARDS[0]].append(dict(story=tok.line(0,'car',4)))
            for k,records in shards.items():
                raw = json.dumps(records).encode()
                fixture['shards'][k] = sha256(raw).hexdigest()
                (root/k).write_bytes(raw)
            blocked = 'data00.json'
            raw = json.dumps([dict(story=banned)]).encode()
            fixture['excluded'][blocked] = sha256(raw).hexdigest()
            (root/blocked).write_bytes(raw)
            with patch.object(cat,'BASE',root),patch.object(cat.holdout,'exclude',return_value={cat.canonical(banned)}):
                with redirect_stdout(StringIO()):
                    pools = cat.eligible(fixture,tok,tok.pieces,markers)
            self.assertEqual({len(v) for v in pools.values()},{13})
            with redirect_stdout(StringIO()):
                rows,support = cat.select(pools,schedule,pos,neutral)
                replay,_ = cat.select({k:v[::-1] for k,v in pools.items()},schedule,pos,neutral)
            self.assertEqual(support['backtracks'],0)
            self.assertEqual(support['candidates'],832)
            self.assertEqual(rows.tolist(),replay.tolist())
            for key,choices in pools.items():
                expected = {r.doc for r in sorted(choices,key=cat.Row.rank)[:12]}
                self.assertEqual(expected,{r.doc for r in rows.flat if (r.word,r.pos)==key})
            panel = cat.pack(rows,schedule,pos,markers,neutral,tok,tok.pieces)
            self.assertEqual(panel['ids'].shape,(48,2,8,16))
            manifest = dict(prior=[],markers=markers.tolist(),neutral=neutral)
            scores = dict(support=support,galleries=48,documents=768,masked=768)
            def check(data):
                return audit.verify_layout(data,tok.pieces,manifest,scores)
            self.assertEqual(check(panel),cat.review(panel))
            with patch.object(audit,'BASE',root):
                audit.verify_source(panel,fixture,tok,tok.pieces)
                with self.assertRaises(AssertionError):
                    audit.verify_source(dict(panel,offset=panel['offset']+1),fixture,tok,tok.pieces)
            for key in ('pos','doc','word','ids','text'):
                broken = panel[key].copy()
                broken[0,0,0] = broken[0,1,0]
                with self.assertRaises(AssertionError,msg=key):
                    check(dict(panel,**{key:broken}))
            # Make the top-ranked option conflict with every opposing option in gallery 1.
            # The search must reconsider it even with seven unrelated slots in between.
            a = (cat.GROUPS[0][schedule[0,0,0]],4)
            b = (cat.GROUPS[0][schedule[0,1,0]],11)
            pools[a][0] = replace(pools[a][0],text=' shared')
            pools[b] = [replace(r,text=' shared') for r in pools[b]]
            with redirect_stdout(StringIO()):
                repaired,info = cat.select(pools,schedule,pos,neutral)
            self.assertGreater(info['backtracks'],0)
            self.assertEqual(repaired[0,0,0],pools[a][1])
            pools[a] = [replace(r,text=' shared') for r in pools[a]]
            with redirect_stdout(StringIO()),self.assertRaisesRegex(ValueError,'No feasible'):
                cat.select(pools,schedule,pos,neutral)
            pools['knife',11] = pools['knife',11][:11]
            with redirect_stdout(StringIO()),self.assertRaisesRegex(ValueError,'knife'):
                cat.select(pools,schedule,pos,neutral)

    def test_training_hits_on_seams(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            common = np.arange(100,dtype='<u2')
            common.tofile(root/'train.bin')
            x = np.arange(200,520,dtype='<u2').reshape(4,80)
            q = np.arange(600,664,dtype='<u2').reshape(4,16)
            np.savez(root/'pairs.npz',Passage=x[:,:64],Next=x[:,64:],Synopsis=q)
            decoy = common[8:24].copy()
            decoy[8] = 0
            r = np.array([common[:16],common[-16:],common[14:30],x[0,48:64],x[0,49:65],x[1,63:79],
                          x[1,64:80],q[1],x.ravel()[72:88],q.ravel()[8:24],decoy])
            wanted = {bytes(line):i for i,line in enumerate(r)}
            markers = [line[4 if i%2 else 11] for i,line in enumerate(r)]
            self.assertEqual(cat.scan(common,markers,wanted,chunk=9),dict(starts=85,hits=[0,1,2]))
            self.assertEqual(cat.scan(x,markers,wanted,chunk=128),dict(starts=260,hits=[3,4,5,6]))
            self.assertEqual(cat.scan(q,markers,wanted),dict(starts=4,hits=[7]))
            self.assertEqual(cat.scan(common[:8],markers,wanted),dict(starts=0,hits=[]))
            self.assertEqual(cat.scan(common[:32],[999],wanted),dict(starts=17,hits=[]))
            observed = audit.find_hits(root,root,r,chunk=13)
            self.assertEqual(observed['F257'],dict(starts=85,hits=[0,1,2]))
            self.assertEqual(observed['Passage'],dict(starts=196,hits=[3]))
            self.assertEqual(observed['Boundary'],dict(starts=60,hits=[4,5]))
            self.assertEqual(observed['Next'],dict(starts=4,hits=[6]))
            self.assertEqual(observed['Synopsis'],dict(starts=4,hits=[7]))


if __name__ == '__main__':
    unittest.main()

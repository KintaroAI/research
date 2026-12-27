import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path


import duet_read as dr


def fixture():
    def row(i, role):
        return f'{role} {i:03d}\n'.ljust(127, '.') + (' ' if i%2 else '\n')
    def rows(label):
        return [row(i,label) for i in range(100)]
    return dict(prompts=rows('context'), real=rows('source'),
                arms={k: dict(text=rows(str(j))) for j,k in enumerate(dr.ARMS[:-1])})


class DuetReadTest(unittest.TestCase):
    def test_packets_are_balanced_and_masked(self):
        w = fixture()
        files, key = dr.packets(w)
        self.assertEqual((files,key), dr.packets(w))
        self.assertEqual(len(files),9)
        covered = Counter()
        for name, text in files.items():
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), key[name]['sha256'])
            trials = key[name]['trials']
            self.assertEqual(sorted(i for k,i in trials), list(range(100)))
            self.assertEqual(sorted(Counter(k for k,i in trials).values()), [11]*8+[12])
            covered.update((k,i) for k,i in trials)
            for t, (line, (k,i)) in enumerate(zip(text.splitlines(),trials,strict=True), 1):
                y = w['real'] if k=='real' else w['arms'][k]['text']
                self.assertEqual(line.replace(r'\n','\n').split('|'),
                                 [f'{t:03}',w['prompts'][i],y[i]])
        self.assertEqual(covered,Counter((k,i) for k in dr.ARMS for i in range(100)))

    def test_input_validation(self):
        w = fixture()
        w['prompts'][1] = w['prompts'][3]
        with self.assertRaises(ValueError):
            dr.packets(w)
        for c in ('|','\\','\r'):
            w = fixture()
            w['arms']['random']['text'][0] = c*128
            with self.assertRaises(ValueError):
                dr.packets(w)

    def test_paired_grades(self):
        _,key = dr.packets(fixture())
        # Variation in identical relevance rows cancels exactly under a paired draw.
        codes = {name: ' '.join(f'{i%2}{int(k=="solo")}{int(i<40)}0' for k,i in sheet['trials'])
                 for name,sheet in key.items()}
        result = dr.grades(key,codes)
        self.assertEqual(result['arms']['solo'],dict(n=100, grammar=.5, meaning=1., relevance=.4, continuity=0.))
        self.assertEqual(result['contrasts']['solo']['real']['meaning'], [1.]*3)
        self.assertEqual(result['contrasts']['real']['solo']['meaning'], [-1.]*3)
        self.assertEqual(result['contrasts']['compete_parent']['compete_self']['relevance'], [0.]*3)
        self.assertEqual(result['by_prompt']['solo'][11],[1,1,1,0])

    def test_reject_malformed_grades(self):
        _,key = dr.packets(fixture())
        responses = {k:'0100 '*100 for k in key}
        for missing in ('0100 '*99, '0100 '*99+'1234'):
            with self.assertRaises(ValueError):
                dr.grades(key,{**responses,'r0':missing})
        del responses['r0']
        with self.assertRaises(ValueError):
            dr.grades(key,responses)

    def test_changed_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            w = fixture()
            (out/'writing.json').write_text(json.dumps(w))
            files, key = dr.packets(w)
            blind = out/'blind'
            blind.mkdir()
            (out/'key.json').write_text(json.dumps(key))
            (blind/'rubric.md').write_bytes(dr.RUBRIC.read_bytes())
            for k, packet in files.items():
                (blind/f'{k}.txt').write_text(packet)
                (blind/f'{k}.ratings').write_text('0100 '*100)
            (blind/'r8.txt').write_text('stale')
            with self.assertRaisesRegex(ValueError,'changed'):
                dr.run(out,score=True)

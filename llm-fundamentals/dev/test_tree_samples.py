"""F161 supplement. CPU fixtures only, with no corpus or trained weights."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import crossed
from story_normalized import normalized
import story_sample
import tree_samples as samples


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_native_tree(self):
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            directory = Path(tmp)
            (directory/'setup.json').write_text('{}')
            path = directory/'Tree-1461-final.pt'
            torch.default_generator.manual_seed(161)
            model = crossed.Reader('Tree')
            torch.save(model.state_dict(), path)
            sha = samples.digest(path)
            original = story_sample.Stream, story_sample.T
            logits = []
            for width in (2048, 8192):
                # Exercises story_sample.generate with the full batch, all
                # eight seeds and its native parallel check.
                rows = samples.tree_record(directory, directory, width, 1461, sha)
                self.assertEqual(original, (story_sample.Stream, story_sample.T))
                self.assertEqual(len(rows), 8)
                self.assertGreater(max(r['n'] for r in rows), 512)
                self.assertTrue(all(r['max_error'] < 1e-8 for r in rows))
                with patch.object(samples, 'decode', side_effect=AssertionError('rerolled')):
                    again = samples.tree_record(directory, directory, width, 1461, sha)
                    self.assertEqual(rows, again)
                # A separate pass inverts the CDF from the saved bytes.
                row = rows[0]
                prompt = row['prompt'].encode()
                extra = bytes.fromhex(row['hex'])
                tokens = torch.zeros(1, width, dtype=torch.long)
                tokens[0, :len(prompt)+len(extra)] = torch.tensor(list(prompt+extra))
                with normalized(capacity=width), torch.inference_mode():
                    reader = samples.check_story_depth.load_model(path, 'Tree').double()
                    parallel = reader(tokens)[0, len(prompt)-1:len(prompt)+len(extra)-1]
                    logits.append(parallel[0].clone())
                    draws = torch.rand(720, dtype=torch.float64,
                                       generator=torch.Generator().manual_seed(14600))
                    cdf = torch.softmax(parallel/.8, dim=-1).cumsum(-1)
                    indices = torch.searchsorted(cdf, draws[:len(extra), None].contiguous())
                    self.assertEqual(bytes(indices.clamp_max(255).flatten().tolist()), extra)
            # The longer context adds two empty mean slots even at byte zero.
            self.assertGreater(float((logits[1]-logits[0]).abs().max()), 1e-6)
            with self.assertRaisesRegex(ValueError, 'checkpoint mismatch'):
                samples.tree_record(directory, directory, 8192, 1461, 'bad')
            saved = directory/'tree-8192-1461.json'
            saved.write_text(saved.read_text().replace('"seed": 14600', '"seed": 14601'))
            with self.assertRaisesRegex(ValueError, 'damaged record'):
                samples.tree_record(directory, directory, 8192, 1461, sha)


def fixture_rows():
    rows = []
    for i, prompt in enumerate(story_sample.PROMPTS):
        data = (b' tested the reader.\nThis is synthetic text.\n'*16 + b'\n' if i else
                b' sampled a line. </script> <b>!\xff\n\n')
        rows.append(dict(prompt=prompt, seed=14600+i, n=len(data), hex=data.hex(),
                         continuation=data.decode(errors='replace'), stopped=True, max_error=1e-12))
    return rows


def save(path, obj):
    path.write_text(json.dumps(obj))
    return samples.digest(path)


def fixture(root, repeat):
    """Write only dummy identities and inert checkpoint bytes, never load weights."""
    out, short, previous, cost = (root/str(n) for n in (161, 156, 157, 159))
    for d in (out, short, previous, cost):
        d.mkdir(exist_ok=True)
    def fake_fit(folder, arm, seed):
        name = f'{arm}-{seed}'
        weights = folder/(name+'-final.pt')
        weights.write_bytes((folder.name+name).encode())
        loss = dict(Dense=.75, Cross=.85, Tree=.73)[arm]
        return dict(stable=True, final=dict(accuracy=.81, bpb=loss, checkpoint_sha=samples.digest(weights),
                                            step=100000, bytes=1638400000))

    for folder, study in ((short,156),(previous,157)):
        sampleset, fits = {}, {}
        for seed in samples.SEEDS:
            for arm in ('Dense','Cross','Tree') if study == 156 else ('Dense','Cross'):
                name = f'{arm}-{seed}'
                fit = fits[name] = fake_fit(folder, arm, seed)
                if arm != 'Tree':
                    sampleset[name] = dict(sha=fit['final']['checkpoint_sha'], rows=fixture_rows())
        setup = save(folder/'setup.json', dict(study=study, torch=torch.__version__, shape=[2,8192]))
        save(folder/'verified.json', dict(setup_sha=setup, qualified=True, normalization='F151',
             study=study, fits=fits, stable={name:True for name in fits}))
        save(folder/'samples.json', dict(temperature=.8,max_bytes=720,fits=sampleset))

    arms = {arm:dict(ms=12.) for arm in ('Dense','Cross','Tree')}
    save(cost/'verified.json',dict(setup=save(cost/'setup.json',{}),timing=save(cost/'timing.json',{}),
         verifier=samples.digest(samples.HERE/'check_normalized_cost.py'),device=dict(name='4090'),
         shapes={shape:dict(arms=arms) for shape in samples.SHAPES.values()}))
    identity = dict(normalization='F151', source={}, files={}, schedule='schedule', draws={})
    setup = save(out/'setup.json',identity)
    seeds = samples.SEEDS[:repeat]
    pairs = {str(seed): {a:dict(baseline_bpb=b,bpb=.73-b,ci95=[-.04,.0])
                         for a,b in [('Dense',.75),('Cross',.85)]} for seed in seeds}
    save(out/'verified.json',dict(identity, setup_sha=setup, cost=samples.digest(cost/'verified.json'),
         prior_verified=samples.digest(previous/'verified.json'),healthy=True,pairs=pairs,
         fits={f'Tree-{s}':fake_fit(out, 'Tree', s) for s in seeds}))
    return out, short, previous, cost


def fake_build(paths, **kwargs):
    with patch.object(samples.training,'qualified', lambda n,p:samples.read(p/'setup.json')), \
         patch.object(samples.training,'identities', lambda n:dict(normalization='F151',study=n)), \
         patch.object(samples.tree_long,'identities', return_value=dict(normalization='F151')), \
         patch.object(samples, 'decode', return_value=fixture_rows()) as decode:
        samples.build(*paths, **kwargs)
        return decode.call_count


class Supplement(unittest.TestCase):
    def test_fixed_rows(self):
        samples.check_rows(fixture_rows(),8192)
        for bad, why in ((dict(seed=14601),'order'), (dict(prompt='changed'),'order'),
                         (dict(max_error=1e-8),'logits'),(dict(n=0),'length'),
                         (dict(continuation='edited'),'bytes'),(dict(stopped=False),'stopping'),
                         (dict(continuation='a\n\nb\n\n',n=6,hex='610a0a620a0a'),'stopping')):
            rows = fixture_rows()
            rows[0].update(bad)
            with self.assertRaisesRegex(ValueError, why):
                samples.check_rows(rows,2048)

    def test_partial_and_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = fixture(Path(tmp),1)
            out,short,previous,cost = paths
            original = [samples.digest(d/'samples.json') for d in [short,previous]]
            self.assertEqual(fake_build(paths,short_only=True), 2)
            with self.assertRaisesRegex(ValueError, 'missing saved'):
                fake_build(paths,page_only=True)
            self.assertEqual(fake_build(paths), 1)
            def starts():
                text = (out/'tree.html').read_text()
                self.assertNotIn('</script> <b>',text)
                data = json.loads(text.split('id="payload">')[1].split('</script>')[0])
                self.assertEqual(data['contexts']['2048']['1462']['Tree']['rows'],fixture_rows())
                return data['contexts']['8192']
            self.assertNotIn('Tree',starts()['1462'])
            self.assertIn('Tree',starts()['1461'])
            fixture(Path(tmp),2)
            self.assertEqual(fake_build(paths),1)
            self.assertIn('Tree',starts()['1462'])
            self.assertEqual(fake_build(paths,page_only=True),0)
            self.assertEqual(original,[samples.digest(d/'samples.json') for d in [short,previous]])
            data = samples.read(previous/'samples.json')
            data['fits']['Dense-1461']['sha'] = 'substituted'
            save(previous/'samples.json',data)
            with self.assertRaisesRegex(ValueError,'sample identity'):
                fake_build(paths)


if __name__ == '__main__':
    unittest.main()

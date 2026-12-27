"""F00095. Permute each generated row with its own fixed permutation."""
import argparse
import json
from pathlib import Path

import numpy as np
import dream_check as d
from dream_check import te, torch

SEED = 2917
SAMPLES = '322fe8ff7917033affd490a81d2fe6dc13011d3c5e0039524814bc781e5e8100'


def indices():
    generator = np.random.default_rng(SEED)
    return np.stack([generator.permutation(128)+1 for _ in range(64)])


def shuffle(rows):
    positions = indices()
    x = rows.copy()
    x[:, :, 1:] = rows[:, np.arange(64)[:, None], positions]
    np.testing.assert_array_equal(x[:, :, 0], 32)
    np.testing.assert_array_equal(np.sort(x, axis=2), np.sort(rows, axis=2))
    return x


def inputs(a):
    assert te.digest((a.original/'samples.npz').read_bytes()) == SAMPLES
    earlier = json.loads((a.original/'summary.json').read_text())
    assert earlier['inputs']==d.FINGERPRINTS and earlier['results']==d.report(earlier['cases'])
    with np.load(a.original/'samples.npz', allow_pickle=False) as z:
        return earlier, {k: z[k] for k in z.files}


def compare(original, shuffled):
    assert original.keys()==shuffled.keys()
    answer = {}
    for seed in map(str, d.SEEDS):
        stats = {}
        for name, paths in [('ordered', original), ('shuffled', shuffled)]:
            estimates = [v['draws'][seed]['peak'] for v in paths.values()]
            truth = [v['damage'] for v in paths.values()]
            severe = [i for i,v in enumerate(truth) if v>.15]
            assert len(severe)==8
            wrong = {str(c):[k for k,v in paths.items()
                             if (v['draws'][seed]['peak']>c)!=(v['damage']>c)] for c in d.CUTS}
            stats[name] = dict(wrong=wrong, hits=sum(estimates[i]>.15 for i in severe),
                               mae=float(np.abs(np.subtract(estimates, truth)).mean()))
        answer[seed]=stats
    classification=all(row['ordered']['hits']==8 and
                       len(row['ordered']['wrong']['0.15'])<len(row['shuffled']['wrong']['0.15'])
                       for row in answer.values())
    numeric=all(row['ordered']['mae']<row['shuffled']['mae'] for row in answer.values())
    return dict(classification=classification, numeric=numeric, draws=answer)


@torch.inference_mode()
def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    if any(a.out.iterdir()):
        raise FileExistsError('Use an empty output directory')
    earlier, samples = inputs(a)
    rows = {k:shuffle(x) for k,x in samples.items()}
    raw = {k:(getattr(a,k)/'summary.json').read_bytes() for k in d.FINGERPRINTS}
    assert {k:te.digest(v) for k,v in raw.items()}==d.FINGERPRINTS
    sources = {k:json.loads(v) for k,v in raw.items()}
    te.configure()
    losses, cases = {}, {}
    for base, source in [('64','base'), ('67','second')]:
        for order in ('SG','GS'):
            start=base+'-'+order
            path=order+'-winner.pt'
            ref=sources[source]['arms'][order]['winner']
            nets=d.restore(getattr(a,source)/path,ref['hashes']['8192'])
            batches={}
            for seed in map(str,d.SEEDS):
                key=seed+'-'+start
                batches[seed]=torch.tensor(rows[key],device='cuda',dtype=torch.long)
                losses[key]=d.raw_losses(nets,batches[seed])
            for name,folder,_,endpoint in d.variants(a,sources,base,order):
                key=name+'-'+order
                changed=d.restore(folder/path,endpoint['hashes'])
                damage=earlier['cases'][key]['damage']
                assert endpoint['result']['peak']==damage
                draws={}
                for seed,batch in batches.items():
                    matrix=d.raw_losses(changed,batch)
                    losses[seed+'-'+key]=matrix
                    draws[seed]=d.assess(d.cost(losses[seed+'-'+start]),d.cost(matrix),damage)
                cases[key]=dict(start=start, damage=damage, draws=draws)
                print(key, *(round(v['peak'],5) for v in draws.values()))
    np.savez_compressed(a.out/'samples.npz',**rows)
    np.savez_compressed(a.out/'losses.npz',**losses)
    decision=compare(earlier['cases'],cases)
    print(decision)
    te.save_json(a.out,dict(inputs=d.FINGERPRINTS, cases=cases, results=d.report(cases),
                            comparison=decision, seed=SEED, samples=SAMPLES))


def verify(a):
    earlier,original=inputs(a)
    current=json.loads((a.out/'summary.json').read_text())
    assert current['comparison']==compare(earlier['cases'],current['cases'])
    assert current['seed']==SEED and current['samples']==SAMPLES
    with np.load(a.out/'samples.npz', allow_pickle=False) as z:
        assert set(z.files)==set(original)
        for key,rows in original.items():
            shuffled=z[key]
            rng=np.random.default_rng(2917)
            for row in range(64):
                permutation=np.arange(1,129)
                rng.shuffle(permutation)
                np.testing.assert_array_equal(shuffled[:, row, 1:],rows[:, row][:, permutation])
                assert (shuffled[:, row, 0]==32).all()
    print('Exact permutations and both decisions verified')


def page(a):
    previous,samples=inputs(a)
    current=json.loads((a.out/'summary.json').read_text())
    def decode(rows):
        return {k:[[bytes(row).decode('ascii') for row in part] for part in rows[k]] for k,part in rows.items()}
    text=Path(__file__).with_name('dream_order.html.in').read_text()
    with np.load(a.out/'samples.npz', allow_pickle=False) as z:
        data=[previous,current,decode(samples),decode(z)]
    (a.out/'comparison.html').write_text(text.replace('__DATA__',json.dumps(data,allow_nan=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('run','verify','page'))
    for field in (*d.FINGERPRINTS,'out','original'):
        p.add_argument('--'+field,type=Path,required=True)
    a=p.parse_args()
    {'run':run,'verify':verify,'page':page}[a.action](a)

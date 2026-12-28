"""F109. Reserve normalized GPT-3.5 story excerpts disjoint from earlier practice."""
from pathlib import Path
import json
import sys
import numpy as np
from tree_text import mt, WIDTH, windows, SWAP
from learning_text import FIXED, check, previous

SHARDS = {
    4: 'd60ca4e97cf6783d5e2a84cbb9e392c8b35e6baa03540c231236a4b7f410c0f0',
    5: 'f31371c56d6421ec237aa8a94da9d007dbcbe1218d599515aba24ddc50e50617',
}
SOURCE = {
    'data.npz': '23e010a4594681a317bd6a27bc6945714ca73b2eeb672e28be54a4f1a1498b8e',
    'SG/Table.npz': 'ca7ec5a5615446a69b1f76d28fdf780e94998fcbc6193414553190815629273b',
    'SG/Table.pt': '6057ac5278e42cc25d58f79287f51f9c6ac9747b3dd7f77d63ec44fb5f44bed2',
    'SG/summary.json': '115f816248c23e007728c5e5d888ea58efc0813ef78033e9bdcbab0e8604611e',
    'GS/Table.npz': '5f92de3fd52ee38e8111fa598cdf2db771e321cd518ac7263aa66f950f3f0a3d',
    'GS/Table.pt': 'bb8c70e8e85ff8af2c2ddea41f941bb6af9da6992510009900eb75437d57fbca',
    'GS/summary.json': '9ba0fa60be068a0bed38e3b91b715694fa5042d2da59658361740727696a8fbc',
}
SEED = 2941
STEPS, HELD = 65_536, 512


def checked(base, name):
    path = base/name
    if mt.digest(path.read_bytes()) != SOURCE[name]:
        raise ValueError('F107 input changed at '+str(path))
    return path


def history(tree, fixed, base):
    _, old, _ = previous(tree)
    check(fixed, FIXED, ['data.npz'])
    with np.load(fixed/'data.npz') as f:
        old['F102'] = f['test'].tobytes()
    with np.load(checked(base,'data.npz')) as f:
        old['F107-train'] = f['train'].tobytes()
        old['F107-base'] = f['train'][f['labels']%2==1].tobytes().translate(SWAP)
        prior = f['test']
        old['F107-test'] = prior.tobytes()
    seen = set()
    for text in old.values():
        seen.update(windows(text,48))
    return seen, prior


def accept(row, seen):
    pieces = set(windows(row,48))
    if not pieces.isdisjoint(seen):
        return False
    seen.update(pieces)
    return True


def build(tree, fixed, base, out):
    rng = np.random.default_rng(SEED)
    seen, prior = history(tree, fixed, base)
    rows, starts, rejected = [], [], 0
    for index,digest in SHARDS.items():
        path = mt.FILES['data03'][0].with_name(f'data{index:02}.json')
        raw = path.read_bytes()
        if mt.digest(raw) != digest:
            raise ValueError(str(path))
        for pos, story in enumerate(json.loads(raw)):
            if story['source'] != mt.TAGS['H']:
                continue
            blob = mt.normalize(story['story'])
            if len(blob) < WIDTH:
                continue
            offset = int(rng.integers(len(blob)-WIDTH+1))
            row = blob[offset:offset+WIDTH]
            if not accept(row, seen):
                rejected += 1
                continue
            rows.append(row)
            starts.append([index,pos,offset])
            if len(rows) == STEPS+HELD:
                break
        print(index,len(rows),'selected, rejected',rejected)
        if len(rows) == STEPS+HELD:
            break
    assert len(rows) == STEPS+HELD and prior.shape == (2560,WIDTH)
    order = rng.permutation(len(rows))
    h = np.frombuffer(b''.join(rows), np.uint8).reshape(-1, WIDTH)[order]
    arrays = dict(train=h[:STEPS], test=np.concatenate([prior,h[STEPS:]]),
                  offsets=np.array(starts,dtype=np.int32)[order])
    meta = dict(seed=SEED, rejected=rejected, sources=SHARDS, base=SOURCE,
                hashes={k:mt.digest(v.tobytes()) for k,v in arrays.items()})
    out.mkdir(parents=True, exist_ok=True)
    data, info = out/'data.npz',out/'data.json'
    encoded = json.dumps(meta,indent=2)+'\n'
    if data.exists() or info.exists():
        if info.read_text()!=encoded:
            raise ValueError('Use a new destination')
        with np.load(data) as saved:
            for k,v in arrays.items():
                np.testing.assert_array_equal(saved[k],v,strict=True)
    else:
        np.savez(data,**arrays)
        info.write_text(encoded)
    print('Sealed data',meta['hashes'])


if __name__ == '__main__':
    build(*map(Path,sys.argv[1:]))

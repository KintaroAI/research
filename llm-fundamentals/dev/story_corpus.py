"""F146: construct disjoint, deterministic TinyStories byte streams from JSON."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parent/'data/tinystories/TinyStories_all_data'
SPLITS = {'validation':(256, [0]), 'report':(4096, [49]), 'train':(800000, range(2,49))}


def fingerprint(raw):
    return sha256(raw).hexdigest()


def canonical(story):
    return sha256(' '.join(story.casefold().split()).encode()).digest()


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    manifest = cache/'manifest.json'
    if manifest.is_file():
        result = json.loads(manifest.read_text())
        assert result['code']==fingerprint(Path(__file__).read_bytes())
        for key in SPLITS:
            assert result[key]['sha']==fingerprint(np.memmap(cache/(key+'.bin'), mode='r', dtype='u1'))
        return result
    seen = set()
    result = {'code':fingerprint(Path(__file__).read_bytes()), 'shards':{}}
    for split, (rows, shards) in SPLITS.items():
        end = 1 + rows*2048
        dst = cache/(split+'.bin')
        used=duplicates=empty=0
        with dst.open('wb') as f:
            for shard in shards:
                name = f'data{shard:02d}.json'
                raw = (BASE/name).read_bytes()
                result['shards'][name] = fingerprint(raw)
                for example in json.loads(raw):
                    story = example['story'].strip()
                    if not story:
                        empty+=1
                        continue
                    key = canonical(story)
                    if key in seen:
                        duplicates+=1
                        continue
                    seen.add(key)
                    if used:
                        f.write(b'\n\n')
                    f.write(story.encode())
                    used+=1
                    if f.tell()>=end:
                        break
                print(split,name,used,'unique',duplicates,'duplicates',f.tell(),flush=True)
                if f.tell()>=end:
                    break
            if f.tell()<end:
                raise ValueError('insufficient disjoint stories')
            f.truncate(end)
        blob = np.memmap(dst, mode='r', dtype='u1')
        result[split] = dict(sha=fingerprint(blob), used=used, duplicates=duplicates,
                             empty=empty, nbytes=len(blob), rows=rows)
    assert len(seen)==sum(result[k]['used'] for k in SPLITS)
    manifest.write_text(json.dumps(result,indent=2)+'\n')
    return result


def check(cache):
    """Independently check shifted inputs and count all cross-split collisions."""
    obs = prepare(cache)
    held = set()
    overlaps=errors=0
    for split, (n, _) in SPLITS.items():
        data = np.memmap(cache/(split+'.bin'), mode='r', dtype='u1')
        assert len(data)==n*2048+1
        counts = np.zeros(65536,dtype=np.int64)
        for i in range(0,n,2048):
            raw = data[2048*i:2048*min(i+2048,n)+1]
            batch = np.lib.stride_tricks.sliding_window_view(raw, 2049)[::2048]
            errors += np.count_nonzero(batch[:,:-1].ravel()!=raw[:-1])
            errors += np.count_nonzero(batch[:,1:].ravel()!=raw[1:])
            hashes = [sha256(row).digest() for row in batch[:,1:]]
            overlaps+=sum(h in held for h in hashes)
            if split != 'train':
                held.update(hashes)
            if split in ('train','report'):
                counts+=np.bincount(256*raw[:-1].astype('i4')+raw[1:],minlength=65536)
        if split=='report':
            report=counts
        if split=='train':
            bigram=counts.reshape(256,256)+.5
            bits= -np.log2(bigram/bigram.sum(1,keepdims=True))
            obs['bigram'] = float(bits.ravel()@report/report.sum())
    obs.update(shift_errors=int(errors),overlaps=overlaps)
    return obs


if __name__=='__main__':
    print(json.dumps(prepare(Path(sys.argv[1])),indent=2))

"""Independently recover every F468 word from the archived BF16 scores and seed."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np


def filehash(p):
    with p.open('rb') as f:
        h = sha256()
        for b in iter(lambda:f.read(65536),b''):
            h.update(b)
        return h.hexdigest()


def audit(root,early,compact,corpus):
    data = np.fromfile(corpus/'report.bin',dtype='<u2',count=65537*8)
    setup = json.loads((root/'setup.json').read_text())
    report = json.loads((root/'verified.json').read_text())
    assert report==json.loads((root/'scores.json').read_text())
    assert report['raw']==filehash(root/'outputs.npz')
    assert report['setup']==filehash(root/'setup.json')
    assert setup['f456']==filehash(early/'verified.json')
    assert setup['f464']==filehash(compact/'verified.json')
    records = np.load(root/'outputs.npz')
    count = 0
    total = 0
    for n,levels in [(1024,3),(4096,3),(16384,4),(65536,5),(262144,5)]:
        row = report['table'][str(n)]
        k = 2048 if n==262144 else 256
        assert row["graphs"]==(4 if n==65536 else levels) and row['samples']==k
        assert len(row['windows'])==(1 if k==2048 else 8)
        prefixes = []
        for i,item in enumerate(row['windows']):
            at = i*65537
            assert item['start']==at and item['seed']==468000+count
            assert item['prompt']==sha256(data[at:at+n-k+1].astype('i8').tobytes()).hexdigest()
            g = np.random.default_rng(item['seed']).gumbel(size=(k,10000)).astype('f4')
            chosen = []
            for key,logits,digest in (('compact','scores','raw'),('wide','reference','wide')):
                raw = records[f'{n}_{i}_{logits}']
                assert raw.shape==(k,10000) and raw.dtype==np.uint16
                assert sha256(raw.tobytes()).hexdigest()==item[digest]
                z = (raw.astype('u4')<<16).view('f4')
                assert np.isfinite(z).all()
                ids = np.argmax(z+g*np.float32(.85),1)
                np.testing.assert_array_equal(ids,records[f'{n}_{i}_{key}'])
                chosen.append(ids)
            same = int(np.cumprod(chosen[0]==chosen[1]).sum())
            assert same==item['same']
            prefixes.append(same)
            count += 1
            total += k
        for m in [16,64,256,k]:
            assert sum(x>=m for x in prefixes)==row['matched'][str(m)]
    assert count==33 and total==10240 and len(records)==count*4 and report['decision']=='success'
    print('Recovered 10,240 compact and 10,240 FP32-key choices, prompts, budgets and divergence.')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))

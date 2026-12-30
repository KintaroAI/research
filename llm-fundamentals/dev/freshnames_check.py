"""F413. Independently audit the new name panel before loading the reader."""
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

import audit325
import freshnames_panel as panel
from audit257 import digest, load
from audit311 import overlap


def checked(out):
    src = load(out/'source.json')
    assert digest(panel.SPEC) == src['spec']
    assert digest(panel.SPEC.with_suffix('.md')) == load(panel.SPEC)['plan_sha256']
    assert src['code'] == panel.code()
    for name in ('rows.json', 'panel.npz'):
        assert digest(out/name) == src[name.split('.')[0]]
    return src


def check(out, root):
    src = checked(out)
    assert set(src['shards']) == set(panel.SHARDS+panel.EXCLUDE)
    banned, templates, passages, queries = panel.references(root)
    rows = load(out/'rows.json')
    with np.load(out/'panel.npz', allow_pickle=False) as z:
        pack = dict(z)
    assert len(rows['names']) == 216 and len(rows['fill']) == 24002
    assert all(r['shard'] in panel.SHARDS for group in rows.values() for r in group)
    assert all(r['filler']['shard'] in panel.SHARDS for r in rows['names'] if r['filler'])
    text = audit325.documents(src, dict(names=rows['names'], text=rows['fill']), root)
    assert len(text) == src['documents']
    assert banned.isdisjoint(map(bytes.fromhex, text))
    assert templates.isdisjoint(r['template'] for r in rows['names'])
    folder = panel.prior.paths(root)[257]
    assert digest(folder/'verified.json') == panel.prior.VERIFIED[257]
    summary = load(folder/'verified.json')
    assert digest(folder/'train.bin') == summary['splits']['train']['sha']
    assert digest(folder/'setup.json') == summary['setup']
    assert digest(folder/'tokenizer.json') == load(folder/'setup.json')['artifacts']['tokenizer.json']
    tok = Tokenizer.from_file(str(folder/'tokenizer.json'))
    changed = audit325.inspect_names(text, tok, rows['names'], pack)
    suffix = pack['context'][:, 0, -96:]
    q = set(map(bytes, suffix))
    assert len(q) == 216 and queries.isdisjoint(q)
    passages.update(map(bytes, pack['context'][:, :, :192].reshape(-1, 64)))
    fill = set(map(bytes, pack['fill']))
    assert len(fill) == 24002 and passages.isdisjoint(fill)
    print('Verified documents, edits, shard balance, queries and control identities')
    for i in range(0, 24002, 512):
        batch = rows['fill'][i:i+512]
        encoded = tok.encode_batch_fast([text[m['doc']] for m in batch], add_special_tokens=False)
        for j, (m, seq) in enumerate(zip(batch, encoded, strict=True)):
            start = m['offset']
            assert 0 < start < len(seq.ids)-64
            assert seq.ids[start:start+64] == pack['fill'][i+j].tolist()
    print('All background IDs recovered from their source stories')
    train = np.memmap(folder/'train.bin', mode='r', dtype='<u2')
    assert not overlap(train, np.ascontiguousarray(suffix)).any()
    assert not overlap(train, np.vstack((changed, pack['fill']))).any()
    print('Independent exact training exclusion passed')
    panel.write(out/'qualified.json', dict(source=digest(out/'source.json'), names=216, fill=24002,
                                            code={k: digest(panel.HERE/(k+'.py')) for k in
                                                  ('freshnames_check', 'audit325', 'audit311')}))


if __name__ == '__main__':
    assert __debug__
    check(*map(Path, sys.argv[1:]))

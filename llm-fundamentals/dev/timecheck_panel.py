"""F432. Restore the second half of each distractor using only its source document."""
from pathlib import Path

import numpy as np
import tokenizers

import confirm_panel
import width_panel
from audit257 import digest, load
from audit329 import arrays
from story_corpus import canonical
from suffix_panel import read

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00420-subword-neighbor.json'
SHARDS = {376: ('data47.json', '2b99095715f364286d022ce5530939bab7a75cca70f5be39a7e19868ceda11a5'),
          386: ('data48.json', '92d89e1121b61e43ceff6b2ad2f87c3cd8b7c69cdac9edcda760b10a7e4c9026')}
GAPS = (0, 32)
N = 3840
eq = np.testing.assert_array_equal


def restore(paths, experiment):
    p = paths[experiment]
    panel = width_panel if experiment == 376 else confirm_panel
    docs = read(SHARDS[experiment])
    assert digest(p/'rows.json') == load(p/'source.json')['rows']
    rows = load(p/'rows.json')
    used = set()
    for subset in rows.values():
        for v in subset:
            assert v['shard'] == SHARDS[experiment][0]
            key = canonical(docs[v['index']]).hex()
            assert key == v['doc'] and key not in used
            used.add(key)
    assert len(used) == 27008
    active, fill = panel.split(arrays(p/'panel.npz'), False)
    tok = tokenizers.Tokenizer.from_file(str(paths[257]/'tokenizer.json'))
    out = np.empty((22656, 128), dtype='<u2')
    records = rows['fill'][256:]
    for i in range(0, len(records), 512):
        batch = records[i:i+512]
        words = tok.encode_batch_fast([docs[r['index']] for r in batch], add_special_tokens=False)
        for j, (r, x) in enumerate(zip(batch, words, strict=True), i):
            offset = r['offset']
            a = np.asarray(x.ids, dtype='<u2')
            assert len(a) >= 194 and 1 <= offset < len(a)-64
            eq(a[offset:offset+64], fill[j])
            start = max(1, offset-64)
            out[j] = a[start:start+128]
            assert start <= offset <= start+64 and start+128 < len(a)
    plan = panel.plan(False)
    for gap in GAPS:
        x = material(active, out, gap)
        # No alternative record can supply the active final 64 IDs.
        assert len(set(map(bytes, x[:N, 64:]))) == N
        assert set(map(bytes, x[:N, 64:])).isdisjoint(map(bytes, out[:, 64:]))
    y, yes, no = visibility(plan)
    assert y.shape == (2*N,) and len(yes) == len(no) == N
    return (active, out, plan), used


def material(active, fill, gap):
    assert gap in GAPS
    return np.vstack((active[:, 32-gap:160-gap], fill))


def visibility(plan):
    loc = np.full((2, 26496), -1, dtype='i4')
    b = np.arange(2)[:, None]
    loc[b, plan['bank']] = np.arange(24576)
    k = plan['query'].ravel()
    label = loc[b, plan['query']].ravel()
    indices = []
    for present in (True, False):
        ix = np.flatnonzero((label >= 0) == present)
        ix = ix[np.argsort(k[ix])]
        eq(k[ix], np.arange(N))
        indices.append(ix)
    return label, *indices


def known_context(active, gap):
    """Give the oracle the right address while keeping the interruption hidden."""
    assert gap in GAPS
    earlier = active[:, 32-gap:160-gap]
    context = np.column_stack((earlier, active[:, 160:256]))
    assert context.shape == (len(active), 224)
    return context

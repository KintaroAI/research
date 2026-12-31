"""F524. Assemble paired retrieval evidence and price the two frozen continuations."""
import numpy as np
import torch
from audit257 import digest, load
from subword_model import Reader
from torch.nn.attention import sdpa_kernel, SDPBackend

PINS = {
    258: ('dense', '01a94285bab0d4ca75a999bf79d4ecc4a68f366086064fe7dd3fef2bf58b2fa4'),
    370: ('offset', 'b0c4504494c7837de418d631fdb7617a1458871874a828d34daeec27c1e62b4c'),
    376: ('width', '18d51bb2dc0fd2c12248ef41e913508128ad30ad47e125badca3229b66718d0a'),
    383: ('finalists', '2108ce9c19ba0b5bc6f97a948b2ada174f74eb6fcfad2d8e2d2d595732f97b52'),
    386: ('confirm', '879bf2f82a379ea64bd62047551407f6908c31fbf7bf0cbc51a38d29ec3b8593'),
    391: ('hedge', 'b0c58101c95cc584eb5dcae863890256fc4b2ecc6c4be049e4ba9c582c24154e'),
    441: ('locate', '89ab7cd03524cc1a06340179ea746c1c794cf0bfd09364606a2eb2442d4ccd31'),
    478: ('lexbank', '26847af5d19edf8fa6c72db7d077449d8c099ab1d6b32da0a5e6e7d67f09e40d'),
}
PANELS = (376, 386, 478)
eq = np.testing.assert_array_equal


def check(paths):
    documents = set()
    for n, path in paths.items():
        result = load(path/'verified.json')
        assert result == load(path/'scores.json') and digest(path/'verified.json') == PINS[n][1]
        assert digest(path/'setup.json') == (result['training'] if n == 258 else result)['setup']
        cfg = load(path/'setup.json')
        if n == 258:
            assert digest(path/'terminal.pt') == result['training']['weights']
        elif n == 441:
            assert digest(path/'pairs.npz') == cfg['pairs']
        elif n in (370, 376, 386):
            assert digest(path/'source.json') == cfg['source']
            source = load(path/'source.json')
            assert digest(path/'rows.json') == source['rows']
            assert digest(path/'panel.npz') == source['panel']
        elif n == 478:
            assert digest(path/'rows.json') == cfg['origins']
            assert digest(path/'sources.npz') == cfg['sources']
        if n in (*PANELS, 370):
            docs = [r['doc'] for group in load(path/'rows.json').values() for r in group]
            assert len(set(docs)) == len(docs) and documents.isdisjoint(docs)
            documents.update(docs)
    return len(documents)


def archive(path, stem, *names):
    file = path/(stem+'.npz')
    if stem not in ('sources', 'panel'):
        assert digest(file) == load(path/'verified.json')['raw'][stem]
    with np.load(file) as a:
        return {key: a[key] for key in (names or a.files)}


def combine(panel, bank, query, final, observed, reference, rank, accepted, key, vector,
            recent, located, forced, soft, stratum):
    n = len(query)
    assert observed.shape == (n, 2, 96) and reference.shape == (n, 64)
    assert final.shape == (n, 2) and (final[:, 0] != final[:, 1]).all()
    assert (final >= 0).all() and (final < len(bank)).all()
    eq(np.arange(n), np.sort(query))
    assert len(np.unique(bank)) == len(bank)
    eq(rank, observed.sum(-1).argmin(1))
    source = bank[final]
    x = panel['active']
    size = x.shape[1]-224
    records = np.vstack((x[:, :size], panel['fill']))
    query_ids = x[query, -128:-32]
    target = x[query, -32:]
    assert size in (64, 128) and len(np.unique(records, axis=0)) == len(records)
    assert key.shape == (len(bank), 128) and vector.shape == (n, 128)
    keys = key[final].astype('f8')
    keys /= np.linalg.norm(keys, axis=2, keepdims=True)
    v = vector.astype('f8')
    cosine = (keys*v[:, None]).sum(-1)/np.linalg.norm(v, axis=1)[:, None]
    # Candidate rows are global record addresses. They can reveal the correct
    # match by integer equality, so only the evaluator may use these labels.
    right = source == query[:, None]
    truth = np.where(right.any(1), right.argmax(1)+1, 0)
    return dict(ask=query, present=np.isin(query, bank), truth=truth, shard=stratum[query],
                records=records[source], query=query_ids, target=target, rank=rank,
                observed=observed, reference=reference, cosine=cosine, accepted=accepted,
                suffix=recent, located=located, winner=forced, soft=soft)


def original(paths, n):
    path = paths[n]
    panel = {k: v[256:] for k, v in archive(path, 'panel').items()}
    plan = archive(path, 'bank')
    trace = archive(path, 'trace', 'keys', 'q', 'reference', *(['tree'] if n == 386 else []))
    refs = archive(path, 'references', 'suffix', 'located')
    if n == 376:
        earlier = paths[383]
        price = archive(path, 'choice-W64', 'final', 'observed')
        final = price['final']
        rank = archive(earlier, 'report', 'Two')['Two']
        accepted = archive(earlier, 'choices', 'accept-Two')['accept-Two'][0]
        forced = archive(earlier, 'forced', 'Two')['Two']
    else:
        price = archive(path, 'choice-Two')
        final, rank, accepted = trace['tree'], price['rank'], price['accepted']
        forced = archive(path, 'read-Two', 'forced')['forced']
    soft = archive(paths[391], str(383 if n == 376 else n), 'Soft')['Soft']
    for b, (bank, query) in enumerate(zip(plan['bank'], plan['query'], strict=True)):
        s = slice(b*3840, (b+1)*3840)
        yield combine(panel, bank, query, final[b, :, :2], price['observed'][s, :2],
            trace['reference'][s], rank[s], accepted[s], trace['keys'][bank], trace['q'][s],
            refs['suffix'][query], refs['located'][query], forced[s], soft[s], np.zeros(3840, 'i4'))


def transfer(path):
    panel = archive(path, 'sources')
    rows = load(path/'rows.json')['active']
    group = np.array([r['shard'] == 'data45.json' for r in rows], 'i4')
    eq(np.bincount(group), [1536, 1536])
    for b, (bank, query) in enumerate(zip(panel['bank'], panel['ask'], strict=True)):
        price = archive(path, f'b{b}-RareKeys')
        keys = archive(path, f'b{b}-keys', 'key', 'v')
        reads = archive(path, f'b{b}-read', 'recent', 'located', 'RareKeys-full', 'RareKeys-mix')
        yield combine(panel, bank, query, price['final'], price['observed'], price['reference'],
            price['rank'], price['accepted'], keys['key'], keys['v'], reads['recent'],
            reads['located'], reads['RareKeys-full'], reads['RareKeys-mix'], group)


def inputs(root):
    paths = {n: root/f'exp_{n:05d}'/('001_'+tag) for n, (tag, _) in PINS.items()}
    docs = check(paths)
    seen_records, seen_queries = set(), set()
    panels = {}
    for n in PANELS:
        if n == 478:
            packet = archive(paths[n], 'sources')
            parts = list(transfer(paths[n]))
        else:
            packet = archive(paths[n], 'panel')
            parts = list(original(paths, n))
        w = packet['active'].shape[1]-224
        bank = np.vstack((packet['active'][:, :w], packet['fill']))
        # Compare the exact last-64 pricing excerpts, including in the 128-ID arm.
        records = set(map(bytes, bank[:, -64:]))
        queries = set(map(bytes, packet['active'][:, -128:-32]))
        assert seen_records.isdisjoint(records) and seen_queries.isdisjoint(queries)
        seen_records.update(records)
        seen_queries.update(queries)
        a = panels[n] = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
        y = a['ask']
        for available in (True, False):
            eq(np.sort(y[a['present'] == available]), np.arange(len(y)//2))
        assert not a['truth'][~a['present']].any()
        assert np.isfinite(a['cosine']).all()
        assert (a['suffix']-a['located']).mean() >= .02
    with np.load(paths[441]/'pairs.npz') as lex:
        labels = lex['labels']
    assert (labels > 0).sum() == 404
    return paths, panels, labels, docs


def reader(path):
    lm = Reader()
    lm.load_state_dict(torch.load(path/'terminal.pt', map_location='cpu', weights_only=True))
    return lm.cuda().eval().requires_grad_(False)


@torch.no_grad()
def cost(model, past, future):
    """Match F258's batches of 32 and teacher forcing on preceding outcomes only."""
    assert future.shape == (len(past), 32) and len(past) % 32 == 0
    seq = np.column_stack((past, future))
    rows = torch.as_tensor(seq, dtype=torch.long, device='cuda')
    values = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        for part in rows.split(32):
            state = model.hidden(model.table(part[:, :-1]))
            z = model.read(state[:, -32:])
            scores = z.double().log_softmax(-1).gather(-1, part[:, -32:, None])
            values.append(-scores[..., 0]/np.log(2.))
    return torch.cat(values).cpu().numpy()


def sample_rows(a):
    return np.r_[0:64, len(a['target'])//2:len(a['target'])//2+64]


def continuations(model, a, sample=False):
    ix = sample_rows(a) if sample else slice(None)
    records, q, y = (a[k][ix] for k in ('records', 'query', 'target'))
    if sample:
        eq(cost(model, q, y), a['suffix'][ix])
        reference = np.column_stack([cost(model, q[:, :i], q[:, i:i+32]) for i in (32, 64)])
        eq(reference, a['reference'][ix])
    options = []
    for j in (0, 1):
        if sample:
            context = np.column_stack((records[:, j, -64:], q))
            prices = np.column_stack([cost(model, context[:, :i], context[:, i:i+32]) for i in (64, 96, 128)])
            eq(prices, a['observed'][ix, j])
        ahead = np.column_stack((records[:, j], q))
        forced = cost(model, ahead, y)
        if sample:
            # The first logits depend only on the observed prefix. Reuse its target.
            changed = (y+413) % 10000
            changed[:, 0] = y[:, 0]
            later = cost(model, ahead, changed)
            eq(later[:, 0], forced[:, 0])
            assert not np.array_equal(later[:, 1:], forced[:, 1:])
        options.append(forced)
    reads = np.stack(options, 1)
    eq(reads[np.arange(len(q)), a['rank'][ix]], a['winner'][ix])
    truth = a['truth'][ix]
    hit = truth > 0
    eq(reads[hit, truth[hit]-1], a['located'][ix][hit])
    return np.concatenate((a['suffix'][ix, None], reads), 1)

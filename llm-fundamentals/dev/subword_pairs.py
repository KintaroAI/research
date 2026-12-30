"""F258. Open F228/F242 name probes, retokenized without cue-dependent cropping."""
from contextlib import nullcontext
from hashlib import sha256
import json
import math
import re

import numpy as np
from tokenizers import Tokenizer
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from story_corpus import BASE, canonical

T = 1024
V = 10000
GROUPS = ('medium', 'far', 'transfer')
SETUPS = {
    228: ('1ae8689573771c4fcdcc9a42c2797ec3cf57379baee645ccf2dbdae9f2766ad0',
          'fb4411d088a10152a970659520d7613f72f4a3d54100bdbfd6c7c3866ff65489'),
    242: ('bb7aef4655a9279bae32e92785ef0ce464cd635fa6d19395c11285c52cee50a9',
          '65ec3558b893e54ac8cb988458c8493b9434fce3c6a8a36059e89833db4de132')
}
TOKENIZER = '6805faed79edd0cbdc8d35b23443c6522f6e1ae85cd9176535e65c8eec00c097'
PIECES = 'f8d5735055445f4eced8a22b64626d4e7b089de2ae1306f11b94eaf13e72f1a4'


def _read(path, digest):
    blob = path.read_bytes()
    assert sha256(blob).hexdigest() == digest, path
    return blob


def _stream(source, folder, report, pilot):
    """Recover all four byte sequences from the pinned TinyStories documents."""
    setup, verified = SETUPS[source]
    meta = json.loads(_read(folder/'setup.json', setup))
    assert json.loads(_read(folder/'verified.json', verified))['setup'] == setup
    assert meta['report'] == sha256(report).hexdigest()
    rows = meta['pilot' if pilot else 'rows']
    assert len(rows) == (8 if pilot else 256)
    shards = meta['selection']['shards' if source == 228 else 'opened']
    raw = np.zeros((len(rows), 2, 2, 8192), dtype=np.uint8)
    for shard in sorted({r['shard'] for r in rows}):
        records = json.loads(_read(BASE/shard, shards[shard]))
        for i, r in enumerate(rows):
            if r['shard'] != shard:
                continue
            story = records[r['index']]['story'].strip()
            assert canonical(story).hex() == r['doc']
            a, b, start = r['first'], r['target'], r['start']
            off = r['report_row']*8192
            original = report[off:off+start-2]+b'\n\n'+story.encode()
            name = r['pair'][r['original']].encode()
            width = len(name)
            assert 2 <= start <= a < b and b-a-width == r['gap']
            assert original[a:a+width] == original[b:b+width] == name
            template = original[start:a]+b'\0'+original[a+width:b]
            assert canonical(template.decode()).hex() == r['template']
            for j, cue in enumerate(r['pair']):
                for k, answer in enumerate(r['pair']):
                    data = original[:a]+cue.encode()+original[a+width:b]+answer.encode()
                    assert len(data) == b+width
                    raw[i,j,k,:len(data)] = np.frombuffer(data, dtype=np.uint8)
        del records
    key = 'pilot_stream' if pilot else 'stream'
    assert sha256(raw).hexdigest() == meta[key]
    if source == 242:
        assert _read(folder/(key+'.bin'), meta[key]) == raw.tobytes()
    return rows, raw


def _encode(r, raw, tok, pieces):
    """Check segmented encodings against uninterrupted BPE. All offsets are half-open."""
    a, b = r['first'], r['target']
    width = len(r['pair'][0].encode())
    data = raw[0,0,:b+width].tobytes()
    left = a-int(data[a-1] == 32)
    right = b-int(data[b-1] == 32)

    def encode(s):
        ids = tok.encode(s.decode(), add_special_tokens=False).ids
        assert b''.join(pieces[t] for t in ids) == s
        return ids

    # Encoding a detached prefix may merge trailing newlines that are
    # separate before a name. Locate boundaries in the intact sequence.
    reference = encode(data)
    edges = np.cumsum([0]+[len(pieces[t]) for t in reference]).tolist()
    prefix = reference[:edges.index(left)]
    gap = reference[edges.index(a+width):edges.index(right)]
    cues = [encode(data[left:a]+name.encode()) for name in r['pair']]
    answers = [encode(data[right:b]+name.encode()) for name in r['pair']]
    n = min(map(len, answers))
    assert n and answers[0][:n] != answers[1][:n] and cues[0] != cues[1]
    # The largest variant determines one shared crop, always before the story.
    limit = len(prefix)+max(map(len, cues))+len(gap)+max(map(len, answers))
    cut = max(0, limit-T)
    drop = sum(len(pieces[t]) for t in prefix[:cut])
    while drop < left and 128 <= data[drop] < 192:
        drop += len(pieces[prefix[cut]])
        cut += 1
    assert cut < len(prefix) and drop < r['start']
    retained = data[drop:r['start']]
    retained.decode()
    words = re.findall(rb'\b\w+\b', retained.lower())
    p = len(prefix)-cut
    spans = [[p, p+len(c)] for c in cues]
    lo, end = [], []
    x = np.zeros((2, 2, T), dtype=np.int64)
    for j, cue in enumerate(cues):
        context = prefix+cue+gap
        assert len(context)-cut == spans[j][1]+len(gap)
        lo.append([len(context)-cut]*2)
        end.append([len(context)-cut+len(ans) for ans in answers])
        for k, answer in enumerate(answers):
            seq = context+answer
            assert seq == encode(raw[j,k,:b+width].tobytes())
            x[j,k,:end[j][k]] = seq[cut:]
    return dict(cue=spans, lo=lo, end=end, token_gap=len(gap), crop_bytes=drop,
                crop_tokens=cut, prefix_counts=[words.count(s.lower().encode()) for s in r['pair']]), x


def prepare(f257, cache, f228, f242, pilot=False):
    tok = Tokenizer.from_str(_read(f257/'tokenizer.json', TOKENIZER).decode())
    pieces = [bytes.fromhex(h) for h in json.loads(_read(f257/'pieces.json', PIECES))]
    assert len(pieces) == tok.get_vocab_size() == V
    report = (cache/'report.bin').read_bytes()
    rows, examples = [], []
    for source, folder in [(228, f228), (242, f242)]:
        meta, raw = _stream(source, folder, report, pilot)
        for i, r in enumerate(meta):
            item, x = _encode(r, raw[i], tok, pieces)
            group = 'transfer' if source == 242 else {2:'medium', 3:'far'}[r['group']]
            rows.append(dict(source=source, row=i, group=group, gap=r['gap'], pair=r['pair'],
                             doc=r['doc'], template=r['template'], **item))
            examples.append(x)
    counts = [sum(r['group'] == g for r in rows) for g in GROUPS]
    assert counts == ([4, 4, 8] if pilot else [128, 128, 256])
    if not pilot:
        assert sum(r['source'] == 242 and r['gap'] < 1024 for r in rows) == 189
    ids = np.stack(examples)
    assert 0 <= ids.min() and ids.max() < V
    return rows, ids


def _queries(rows):
    lo = np.array([r['lo'] for r in rows]).ravel()
    end = np.array([r['end'] for r in rows]).ravel()
    lengths = end-lo
    assert (lo >= 1).all() and (lengths > 0).all() and (end <= T).all()
    b = np.repeat(np.arange(len(lo)), lengths)
    first = np.cumsum(lengths)-lengths
    q = lo[b]-1+np.arange(len(b))-first[b]
    return b, q, first


def _totals(logits, x, b, q, first):
    assert logits.shape == (len(b), V)
    target = torch.as_tensor(x[b, q+1], device=logits.device)
    lp = logits.double().log_softmax(-1).gather(1, target[:,None])
    bits = lp.squeeze(1).cpu().numpy()/math.log(2)
    return np.add.reduceat(bits, first).reshape(-1, 2, 2)


def _forward(model, x, b, q):
    device = next(model.parameters()).device
    tokens, batch, pos = [torch.as_tensor(a, device=device) for a in (x, b, q)]
    flash = sdpa_kernel(SDPBackend.FLASH_ATTENTION) if device.type == 'cuda' else nullcontext()
    with flash, torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        return model(tokens, select=(batch, pos))


def _replay(model, rows, x):
    """Build queries again from the end of the cue. Reduce on CPU with NumPy."""
    requests = []
    for i, r in enumerate(rows):
        for j in range(2):
            start = r['cue'][j][1]+r['token_gap']
            for k in range(2):
                assert start == r['lo'][j][k]
                for t in range(start, r['end'][j][k]):
                    requests.append((i*4+2*j+k, t-1))
    b, q = np.array(requests).T
    logits = _forward(model, x, b, q).double().cpu().numpy()
    assert logits.shape == (len(requests), V)
    scores = np.zeros((len(rows), 2, 2))
    for (i, pos), z in zip(requests, logits, strict=True):
        score = (z[x[i,pos+1]]-np.logaddexp.reduce(z))/math.log(2)
        scores[i//4, (i//2)%2, i%2] += score
    return scores


@torch.no_grad()
def evaluate(model, cases, replay=False):
    rows, ids = cases
    assert ids.shape == (len(rows), 2, 2, T) and ids.dtype == np.int64
    result = np.empty((len(rows), 2, 2))
    for start in range(0, len(rows), 2):  # eight complete contexts per batch
        group = rows[start:start+2]
        x = ids[start:start+2].reshape(-1, T)
        if replay:
            scores = _replay(model, group, x)
        else:
            b, q, first = _queries(group)
            scores = _totals(_forward(model, x, b, q), x, b, q, first)
        result[start:start+2] = scores
    assert np.isfinite(result).all()
    return result


def _stats(scores):
    if not len(scores):
        return dict(n=0)
    a, b, c, d = scores.reshape(-1, 4).T
    return dict(n=len(a), both=int(((a>b)&(d>c)).sum()), reversed=int(((a<b)&(d<c)).sum()),
                correct_bits=float(-(a+d).mean()/2), swapped_bits=float(-(b+c).mean()/2),
                median=float(np.median(((a-b)+(d-c))/2)))


def summary(rows, scores):
    """Strict paired wins. Byte bands follow F242, distance is in intervening subwords."""
    scores = np.asarray(scores, dtype=np.float64)
    assert scores.shape == (len(rows), 2, 2) and np.isfinite(scores).all()
    out = {}
    for name in GROUPS:
        mask = np.array([r['group'] == name for r in rows])
        current = [r for r in rows if r['group'] == name]
        if not current:
            continue
        x = scores[mask]
        gaps = [r['token_gap'] for r in current]
        cue_len = np.diff([r['cue'] for r in current], axis=-1).squeeze(-1)
        lengths = np.array([r['end'] for r in current])-np.array([r['lo'] for r in current])
        same = cue_len[:,0] == cue_len[:,1]
        both = same & (lengths[:,:,0] == lengths[:,:,1]).all(axis=1)
        record = out[name] = dict(**_stats(x), gap_min=min(gaps), gap_max=max(gaps),
                                  gap_median=float(np.median(gaps)),
                                  equal_cue=_stats(x[same]), equal_both=_stats(x[both]))
        if name == 'transfer':
            short = np.array([r['gap'] < 1024 for r in current])
            record.update(short=_stats(x[short]), long=_stats(x[~short]))
    return out


def _synthetic():
    # Unequal cue and answer lengths with a shared first answer ID.
    x = np.zeros((1, 2, 2, T), dtype=np.int64)
    for j, cue in enumerate(([3], [4, 5])):
        for k, ans in enumerate(([42, 43], [42, 44, 45])):
            seq = [2]+cue+[6]+ans
            x[0,j,k,:len(seq)] = seq
    r = dict(cue=[[1,2],[1,3]], token_gap=1, lo=[[3,3],[4,4]], end=[[5,6],[6,7]])
    return [r], x


def _oracle(cases):
    """Make all three decisions from logits at the actual spelling positions."""
    rows, ids = cases
    errors = 0
    for start in range(0, len(rows), 32):
        group = rows[start:start+32]
        x = ids[start:start+32].reshape(-1, T)
        b, q, first = _queries(group)
        cue = (b//2)%2
        for pick, want in [(cue, (len(group),0)), (1-cue, (0,len(group))),
                           (np.zeros_like(cue), (0,0))]:
            # The oracle follows its preferred spelling from the current cue.
            # Up to and including divergence its logits are identical for both completions.
            preferred = (b//2)*2+pick
            logits = torch.zeros(len(q), V)
            logits[torch.arange(len(q)), x[preferred, q+1]] = 30.
            stats = _stats(_totals(logits, x, b, q, first))
            errors += int((stats['both'], stats['reversed']) != want)
    return errors


def _aligned(r, ids):
    """One common prefix, two cues, one gap and two answers, with no other edits."""
    chunks = [set() for _ in range(4)]
    for j, (start, stop) in enumerate(r['cue']):
        for k in range(2):
            lo, end = r['lo'][j][k], r['end'][j][k]
            if not (0 < start < stop <= lo < end <= T and lo-stop == r['token_gap']):
                return False
            x = ids[j,k]
            if x[end:].any():
                return False
            chunks[0].add(x[:start].tobytes())
            chunks[1].add((j, x[start:stop].tobytes()))
            chunks[2].add(x[stop:lo].tobytes())
            chunks[3].add((k, x[lo:end].tobytes()))
    return ([len(c) for c in chunks] == [1, 2, 1, 2] and
            all(len({token for _, token in chunks[i]}) == 2 for i in (1, 3)))


@torch.no_grad()
def checks(model, pilots, cases):
    all_rows = pilots[0]+cases[0]
    assert len(pilots[0]) == 16 and len(cases[0]) == 512
    assert len({r['doc'] for r in all_rows}) == len({r['template'] for r in all_rows}) == 528
    names = sum(not _aligned(r, x) for data in (pilots, cases) for r, x in zip(*data, strict=True))
    oracle = sum(_oracle(data) for data in (pilots, cases, _synthetic()))
    rows, ids = pilots
    # Change every token from the first answer onwards, including padding.
    future = visible = 0.
    for start in range(0, len(rows), 2):
        x = ids[start:start+2].reshape(-1, T)
        b = np.arange(len(x))
        q = np.array([r['lo'] for r in rows[start:start+2]]).ravel()-1
        edited = np.where(np.arange(T)[None,:] > q[:,None], (x+1)%V, x)
        y = _forward(model, x, b, q).float()
        z = _forward(model, edited, b, q).float()
        assert torch.isfinite(y).all() and torch.isfinite(z).all()
        future = max(future, (y-z).abs().max().item())
        view = y.reshape(-1, 2, 2, V)
        visible = max(visible, (view[:,0]-view[:,1]).abs().max().item())
    # Remove cue identity without retaining its length or position as a side channel.
    copies = [dict(r, **{k:[r[k][0]]*2 for k in ('cue', 'lo', 'end')}) for r in rows]
    same = evaluate(model, (copies, np.repeat(ids[:,:1], 2, axis=1)))
    errors = int(np.any(same[:,0] != same[:,1], axis=-1).sum())
    diff = np.abs(evaluate(model, pilots)-evaluate(model, pilots, replay=True))
    return dict(names=names, oracle=oracle, future=future, visible=visible,
                same=errors, reduce=float(diff.max()))

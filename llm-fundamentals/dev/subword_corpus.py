"""F257. Fit training-only ByteLevel BPE and pack the exact open F146 streams."""
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np
import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from audit257 import audit, digest, load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00245-subword-corpus.json'
MANIFEST = '17154126598ca972665402d027a2a30a3ea6745b2d669b2b60da754a98ac1155'
PARTS = ('validation', 'report', 'train')
BLOCK = 65536
VOCAB = 10000


def write(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False)
        f.write('\n')


def bind(cache):
    assert tokenizers.__version__ == '0.22.2'
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    assert digest(cache/'manifest.json') == MANIFEST
    manifest = load(cache/'manifest.json')
    code = {name:digest(HERE/(name+'.py')) for name in
            ('story_corpus','subword_corpus','audit257','test_subword_corpus')}
    assert code['story_corpus'] == manifest['code']
    for part in PARTS:
        path = cache/(part+'.bin')
        assert path.stat().st_size == manifest[part]['nbytes']
        assert digest(path) == manifest[part]['sha']
    return dict(code=code, spec_sha256=digest(SPEC), manifest=MANIFEST,
                inputs={k:manifest[k] for k in PARTS}, tokenizers=tokenizers.__version__,
                library=digest(Path(tokenizers.tokenizers.__file__)), numpy=np.__version__,
                block_bytes=BLOCK, vocab=VOCAB)


def blocks(f, size=BLOCK):
    """Stop at the last blank line, or back up to a UTF-8 boundary on long lines."""
    pending = b''
    while raw := pending + f.read(size+1-len(pending)):
        if len(raw) <= size:
            yield raw
            return
        stop = raw.rfind(b'\n\n', 0, size)
        if stop >= 0:
            stop += 2
        else:
            stop = size
            while raw[stop] & 192 == 128:
                stop -= 1
        assert stop > 0
        yield raw[:stop]
        pending = raw[stop:]


def fit(texts, vocab=VOCAB):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer=trainer)
    assert tok.get_vocab_size() == vocab
    assert tok.normalizer is None and not tok.get_added_tokens_decoder()
    return tok


def byte_map(tok):
    """Invert ByteLevel's byte alphabet directly, even for incomplete UTF-8 units."""
    plain = list(range(33,127))+list(range(161,173))+list(range(174,256))
    table = {chr(i):i for i in plain}
    for i in range(256):
        if i not in plain:
            table[chr(len(table)-len(plain)+256)] = i
    assert set(table) == set(pre_tokenizers.ByteLevel.alphabet())
    pieces = [bytes(table[c] for c in tok.id_to_token(i)) for i in range(tok.get_vocab_size())]
    assert len(set(pieces)) == len(pieces) and all(pieces)
    assert {bytes([i]) for i in range(256)} <= set(pieces)
    return pieces


def check(raw, ids, pieces):
    if not ids or min(ids) < 0 or max(ids) >= len(pieces):
        raise ValueError('invalid text ID')
    if b''.join(map(pieces.__getitem__, ids)) != raw:
        raise ValueError('source bytes changed')


def controls(pieces):
    a, b = pieces.index(b'a'), pieces.index(b'b')
    results = []
    check(b'a', [a], pieces)
    for raw, ids in ((b'b',[a]), (b'a',[b]), (b'a',[VOCAB]), (b'a',[VOCAB+2])):
        try:
            check(raw, ids, pieces)
        except ValueError:
            results.append(1)
        else:
            results.append(0)
    assert all(results)
    return results


def pilot(tok, pieces, cache):
    samples = ['A a A', '  \t  \r\n\n ', 'é e\u0301 🦋 𐀀', '你好, мир!', '\0']
    for name in PARTS:
        with (cache/(name+'.bin')).open('rb') as f:
            samples.extend(x.decode() for x in islice(blocks(f), 3))
    enc = tok.encode_batch_fast(samples, add_special_tokens=False)
    hashes = []
    for text, item in zip(samples, enc, strict=True):
        ids = item.ids
        check(text.encode(), ids, pieces)
        assert tok.decode(ids) == text
        hashes.append(sha256(np.asarray(ids, dtype='<u2')).hexdigest())
    return hashes


def admit(observations):
    spec = load(SPEC)
    rules = spec['input']+spec['control']+spec['measurement']
    for obs, rule in zip(observations, rules, strict=True):
        assert obs['group'] == rule['group'] and obs['metric'] == rule['metric']
        assert obs['count'] >= rule['min_count']
        assert rule['op'] == '==' and obs['value'] == rule['limit']


def preflight(out, cache, meta):
    from io import BytesIO
    with (cache/'train.bin').open('rb') as f:
        prefix = f.read(16*1024**2)
    cut = prefix.rfind(b'\n\n')+2
    assert cut > 1
    prefix = prefix[:cut]
    assert '𐀀'.encode() not in prefix
    texts = [raw.decode() for raw in blocks(BytesIO(prefix))]
    tok = fit(texts)
    repeat = fit(texts)
    assert tok.to_str() == repeat.to_str()
    pieces = byte_map(tok)
    tests = pilot(tok, pieces, cache)
    assert tests == pilot(repeat, pieces, cache)
    assert not (out/'tokenizer.json').exists()
    tok.save(str(out/'tokenizer.json'))
    write(out/'pieces.json', [piece.hex() for piece in pieces])
    artifacts = {k:digest(out/k) for k in ('tokenizer.json','pieces.json')}
    saved = Tokenizer.from_file(str(out/'tokenizer.json'))
    assert tests == pilot(saved, pieces, cache)
    damage = controls(pieces)
    facts = [('inputs','errors',0,len(PARTS)), ('vocabulary','size',tok.get_vocab_size(),2),
             ('roundtrip','errors',0,len(tests)), ('corruption','detected',min(damage),len(damage)),
             ('byte map','errors',0,256), ('repeat','errors',0,2)]
    obs = [dict(group=g,metric=m,value=v,count=c) for g,m,v,c in facts]
    write(out/'setup.json', dict(**meta, observations=obs, artifacts=artifacts, pilot=tests,
                                fit_bytes=cut, fit_sha=sha256(prefix).hexdigest()))
    print('Admission', obs, flush=True)
    admit(obs)


def pack(tok, pieces, src, dst, expected):
    n = k = 0
    counts = np.zeros(len(pieces), dtype='i8')
    offsets = [[0,0]]
    with src.open('rb') as f, dst.open('xb') as g:
        stream = blocks(f)
        while chunk := list(islice(stream, 64)):
            batch = tok.encode_batch_fast([b.decode() for b in chunk], add_special_tokens=False)
            for block, item in zip(chunk, batch, strict=True):
                ids = item.ids
                check(block, ids, pieces)
                row = np.asarray(ids, dtype='<u2')
                g.write(row.tobytes())
                counts += np.bincount(row, minlength=len(pieces))
                n += len(block)
                k += len(ids)
                offsets.append([n,k])
            if len(offsets) % 1024 == 1:
                print(src.name, n, 'bytes', k, 'tokens', flush=True)
    path = dst.with_suffix('.offsets.json')
    write(path, offsets)
    assert n == expected['nbytes'] and dst.stat().st_size == 2*k
    return dict(sha=digest(dst), source=expected['sha'], offsets_sha=digest(path),
                bytes=n, tokens=k, payload_bytes=2*k, bytes_per_token=n/k,
                unused=int((counts==0).sum()), frequencies=counts.tolist(), blocks=len(offsets)-1)


def verify_blocks(tok, src, dst):
    offsets = load(dst.with_suffix('.offsets.json'))
    count = len(offsets)-1
    with src.open('rb') as f, dst.open('rb') as g:
        for i in sorted({0, count//4, count//2, 3*count//4, count-1}):
            n, k = offsets[i]
            end, stop = offsets[i+1]
            f.seek(n)
            g.seek(2*k)
            ids = tok.encode(f.read(end-n).decode(), add_special_tokens=False).ids
            assert np.asarray(ids,dtype='<u2').tobytes() == g.read(2*(stop-k))


def main(mode, out, cache):
    assert __debug__ and mode in ('preflight','run','verify')
    meta = bind(cache)
    out.mkdir(parents=True, exist_ok=True)
    if mode == 'preflight':
        return preflight(out, cache, meta)
    setup = load(out/'setup.json')
    assert all(setup[k] == v for k,v in meta.items())
    admit(setup['observations'])
    for name, expected in setup['artifacts'].items():
        assert digest(out/name) == expected
    tok = Tokenizer.from_file(str(out/'tokenizer.json'))
    pieces = [bytes.fromhex(x) for x in load(out/'pieces.json')]
    assert pieces == byte_map(tok) and len(pieces) == VOCAB
    assert pilot(tok, pieces, cache) == setup['pilot']
    key = digest(out/'setup.json')
    if mode == 'run':
        splits = {}
        for part in PARTS:
            name = part+'.bin'
            score = pack(tok, pieces, cache/name, out/name, meta['inputs'][part])
            splits[part] = score
            print(part, score['tokens'], 'tokens', score['bytes_per_token'], 'bytes/token', flush=True)
        passed = all(s['bytes'] >= 2*s['tokens'] for s in splits.values())
        data = dict(setup=key, decision='success' if passed else 'negative', splits=splits)
        write(out/'scores.json', data)
    else:
        data = load(out/'scores.json')
        assert data['setup'] == key
        for part in PARTS:
            name = part+'.bin'
            verify_blocks(tok, cache/name, out/name)
        audit(out, data)
        write(out/'verified.json', data)
    print(mode, data['decision'], flush=True)


if __name__ == '__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))

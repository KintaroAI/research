"""F00059 independent file format, prefix and scalar probability checks."""
import bisect
import hashlib
import json
import math
import sys

import numpy as np

SYMBOLS = b' abcdefghijklmnopqrstuvwxyz'


def views(blob):
    """Parse all three contiguous sections with ordinary Python memory views."""
    assert sys.byteorder == 'little' and blob[:4] == b'SFX1'
    b = memoryview(blob)
    counts = b[4:40].cast('I')
    assert len(counts) == 9 and counts[0] == 1
    keys, offsets = [], []
    cursor = 40
    for n in counts:
        keys.append(b[cursor:cursor+8*n].cast('Q'))
        cursor += 8*n
    for n in counts:
        offsets.append(b[cursor:cursor+4*(n+1)].cast('I'))
        cursor += 4*(n+1)
    levels = []
    for ids, ind in zip(keys, offsets, strict=True):
        words = b[cursor:cursor+4*ind[-1]].cast('I')
        cursor += 4*ind[-1]
        levels.append((ids,ind,words))
    assert cursor == len(blob)
    return levels


def order_and_cost(args, choice):
    """Tie-break via explicit IDs and lengths. Spend per observed successor."""
    with np.load(args.tree/'tree.npz', allow_pickle=False) as src:
        ids = [src[f'{i}-contexts'] for i in range(1,9)]
        prices = []
        for i, keys in enumerate(ids,1):
            index = np.searchsorted(keys, src[f'{i}-keys']//27)
            prices.append(12+4*np.bincount(index))
        root = 40+9*4+12+4*len(src['0-freq'])
    with np.load(args.ranking/'ranking.npz', allow_pickle=False) as src:
        scores = np.concatenate([src[f'score-{i}'] for i in range(1,9)])
    labels = np.repeat(np.arange(1,9), [len(v) for v in ids])
    order = np.lexsort((np.concatenate(ids),labels,-scores))
    assert hashlib.sha256(order.tobytes()).hexdigest() == choice['rank_sha256']
    amounts = np.concatenate(prices)
    remaining = choice['budget'] - root
    for n, j in enumerate(order):
        if amounts[j] > remaining:
            break
        remaining -= amounts[j]
    assert n == choice['prefix']['kept_nonroot']
    assert amounts[j] == choice['prefix']['next_cost']
    assert remaining == choice['prefix']['remaining']
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return np.split(rank,np.cumsum([len(v) for v in ids])[:-1])


def records(args, files, choice):
    ranks = order_and_cost(args, choice)
    m = choice['prefix']['kept_nonroot']
    limits = {'full':sum(map(len,ranks)), 'original':choice['original_nonroot'], 'selected':m}
    maxima = dict(key=0, count=0, offset=0)
    for method, limit in limits.items():
        spec = choice['sizes'][method]
        blob = files[method].read_bytes()
        assert len(blob) == spec['size'] and hashlib.sha256(blob).hexdigest() == spec['hash']
        skipped = total = successors = 0
        with np.load(args.tree/'tree.npz', allow_pickle=False) as src:
            for depth, (keys, ptr, words) in enumerate(views(blob)):
                source = src[f'{depth}-contexts']
                keep = ranks[depth-1] < limit if depth else np.ones(1, bool)
                expected = source[keep]
                np.testing.assert_array_equal(np.asarray(keys), expected)
                if depth:
                    skipped += int((~np.isin(expected % 27**(depth-1), parents)).sum())
                parents = expected
                widths = src[f'{depth}-distinct'][keep]
                wanted = np.cumsum(np.r_[0,widths],dtype=np.int64)
                np.testing.assert_array_equal(ptr,wanted)
                original = src[f'{depth}-keys']
                use = np.isin(original//27,expected)
                freq = src[f'{depth}-freq']
                np.testing.assert_array_equal(np.asarray(words)%32,original[use]%27)
                np.testing.assert_array_equal(np.asarray(words)//32,freq[use])
                assert len(words) == wanted[-1]
                maxima['key'] = max(maxima['key'], int(expected.max(initial=0)))
                maxima['offset'] = max(maxima['offset'], ptr[-1])
                maxima['count'] = max(maxima['count'], int(freq[use].max(initial=0)))
                total += len(keys)
                successors += len(words)
                if method == 'selected':
                    for record in choice['examples']:
                        if record['depth'] != depth:
                            continue
                        i = bisect.bisect_left(keys,record['key'])
                        assert keys[i] == record['key'] and ptr[i] == record['start']
                        assert ptr[i+1] == record['end']
                        assert list(words[ptr[i]:ptr[i+1]]) == record['words']
                        assert ranks[depth-1][keep][i]+1 == record['rank']
                        code = 0
                        for symbol in record['text'].encode():
                            code = code*27+SYMBOLS.index(symbol)
                        assert code == keys[i]
        assert total == limit+1 == spec['contexts'] and successors == spec['successors']
        assert skipped == spec['skipped_parents']
        assert 13*total + 12*successors == spec['legacy_bytes']
    return maxima


def scalar(levels, text, normalize):
    context = 0
    for symbol in text[:8]:
        context = 27*context + SYMBOLS.index(symbol)
    target = SYMBOLS.index(text[8])
    p = 1./27
    if normalize:
        dist = [p]*27
    longest = -1
    missed_parent = False
    support = 0
    for d, (ids, ptr, words) in enumerate(levels):
        k = context % 27**d
        at = bisect.bisect_left(ids,k)
        if at == len(ids) or ids[at] != k:
            continue
        missed_parent |= longest < d-1
        longest = d
        children = words[ptr[at]:ptr[at+1]]
        hits = total = 0
        for word in children:
            value, symbol = divmod(word,32)
            total += value
            if symbol == target:
                hits = value
        alpha = len(children)*8
        p = (hits + alpha*p)/(total+alpha)
        if d == 8:
            support = total
        if normalize:
            next_dist = [value*alpha for value in dist]
            for word in children:
                value, symbol = divmod(word,32)
                next_dist[symbol] += value
            dist = [value/(total+alpha) for value in next_dist]
            assert abs(math.fsum(dist)-1.) <= 1e-12 and abs(dist[target]-p) <= 1e-12
    return p, longest, support, missed_parent


def audit(args, files, tests, pairs, losses, depths, counts, report):
    maxima = records(args, files, report['selection'])
    skipped, error, distributions = {}, 0., 0
    targets = sum(121*len(rows) for rows in tests.values())
    for name,path in files.items():
        levels = views(path.read_bytes())
        skipped[name] = 0
        for tag,rows in tests.items():
            predicted = []
            for row in rows:
                raw = row.tobytes()
                for i in range(8,129):
                    j = len(predicted)
                    check = j % 512 == 0
                    p, length, support, miss = scalar(levels,raw[i-8:i+1],check)
                    distributions += int(check)
                    skipped[name] += int(miss)
                    assert depths[name][tag][j] == length
                    if name == 'full':
                        assert counts[tag][j] == support
                    predicted.append(p)
            assert len(predicted) == len(rows)*121
            for arm,actual in losses[name][tag].items():
                value = np.asarray(predicted)
                if arm != 'Tree':
                    value = .75*value+.25*np.exp2(-pairs[tag][arm])
                error = max(error,float(abs(np.log2(value)+actual).max()))
                mean = report['results'][name]['probes'][tag][arm]
                assert abs(-np.log2(value).mean()-mean) <= 1e-12
    assert skipped['full'] == 0 < min(skipped['original'],skipped['selected'])
    assert error <= 1e-12
    result = dict(targets=targets, trees=len(files), distributions=distributions,
                  max_loss_delta=error, missing_parent_targets=skipped, largest=maxima)
    (args.out/'audit.json').write_text(json.dumps(result,indent=2)+'\n')

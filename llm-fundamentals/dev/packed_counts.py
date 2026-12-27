"""F00059 count image. Inference requires a single bytes object and NumPy."""
from struct import Struct

import numpy as np

HEADER = Struct('<4s9I')
MAGIC = b'SFX1'
FIXED_BYTES = HEADER.size + 4 * 9
U32 = (1 << 32) - 1
SYMBOLS = 27
MAX_COUNT = U32 >> 5


def encode_word(count, symbol):
    """Check before narrowing. Both sources may have a wider dtype."""
    count, symbol = np.asarray(count), np.asarray(symbol)
    if (count.dtype.kind not in 'iu' or symbol.dtype.kind not in 'iu'
            or count.shape != symbol.shape or np.any(count < 1) or np.any(count > MAX_COUNT)
            or np.any(symbol < 0) or np.any(symbol >= SYMBOLS)):
        raise ValueError('Successor outside the encodable range')
    return (count.astype('<u4') << 5 | symbol.astype('<u4')).astype('<u4')


def offsets(widths):
    if (widths.dtype.kind not in 'iu' or len(widths) > U32
            or np.any(widths < 1) or np.any(widths > SYMBOLS)):
        raise ValueError('Invalid successor lengths')
    end = np.cumsum(widths, dtype=np.uint64)
    if len(end) and int(end[-1]) > U32:
        raise ValueError('Too many successors in one level')
    out = np.zeros(len(end)+1, '<u4')
    out[1:] = end
    return out


def pack(tree, keep):
    """Build the binary once, directly from training records. Keep all answers."""
    keys, starts, words = [], [], []
    for depth in range(9):
        source, mask = tree.levels[depth], keep[depth]
        if mask.dtype != bool or mask.shape != source['contexts'].shape:
            raise ValueError('Invalid training mask')
        ids = source['contexts'][mask]
        if (ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= SYMBOLS**depth)
                or np.any(ids[1:] <= ids[:-1]) or (depth == 0 and len(ids) != 1)):
            raise ValueError('Invalid key order, length or root')
        widths = source['distinct'][mask]
        begin = offsets(widths)
        children = np.repeat(mask, source['distinct'])
        observed = source['keys'][children]
        freq = source['freq'][children]
        if len(observed):
            if np.any(observed[1:] <= observed[:-1]):
                raise ValueError('Invalid answer order')
            np.testing.assert_array_equal(observed // SYMBOLS, np.repeat(ids, widths))
            np.testing.assert_array_equal(np.add.reduceat(freq, begin[:-1]), source['total'][mask])
        keys.append(ids.astype('<u8'))
        starts.append(begin)
        words.append(encode_word(freq, observed % SYMBOLS))
    header = HEADER.pack(MAGIC, *(len(v) for v in keys))
    return b''.join([header, *keys, *starts, *words])


def levels(image):
    """Yield read-only views into the binary. No offsets or totals kept elsewhere."""
    if not isinstance(image, bytes) or len(image) < FIXED_BYTES:
        raise ValueError('Expected immutable binary image including header and sentinels')
    magic, *sizes = HEADER.unpack_from(image)
    if magic != MAGIC or sizes[0] != 1:
        raise ValueError('Wrong format or missing root')
    pos = HEADER.size
    off = pos + sum(sizes) * 8
    answers = off + (sum(sizes)+9) * 4
    for length, n in enumerate(sizes):
        ids = np.frombuffer(image, '<u8', n, pos)
        starts = np.frombuffer(image, '<u4', n+1, off)
        words = np.frombuffer(image, '<u4', int(starts[-1]), answers)
        if starts[0] != 0:
            raise ValueError('Missing first offset')
        yield length, ids, starts, words
        pos += ids.nbytes
        off += starts.nbytes
        answers += words.nbytes
    if answers != len(image):
        raise ValueError('Unexpected bytes after the last successor')


def validate(image):
    """Check the image once at load time, with bounded working storage."""
    for d, keys, starts, words in levels(image):
        for a in range(0, len(keys), 512):
            b = min(a+512, len(keys))
            if (keys[b-1] >= SYMBOLS**d or np.any(keys[a+1:b] <= keys[a:b-1])
                    or (a and keys[a] <= keys[a-1])):
                raise ValueError('Context order or bounds')
            sizes = np.diff(starts[a:b+1].astype(np.int64))
            if np.any(sizes < 1) or np.any(sizes > SYMBOLS):
                raise ValueError('Invalid successor interval')
            chunk = words[starts[a]:starts[b]]
            ids = chunk & 31
            if np.any(ids >= SYMBOLS) or np.any(chunk < 32):
                raise ValueError('Invalid count or symbol')
            bad = ids[1:] <= ids[:-1]
            bad[starts[a+1:b] - starts[a] - 1] = False
            if np.any(bad):
                raise ValueError('Unsorted or duplicate symbols')


def lookup(keys, starts, words, query, target):
    """Decode only the matched successor runs. At most 27 words per query."""
    if not len(keys):
        return None
    idx = np.minimum(np.searchsorted(keys, query), len(keys)-1)
    found = np.flatnonzero(keys[idx] == query)
    if not len(found):
        return None
    where = idx[found]
    begin = starts[where].astype(np.int64)
    widths = starts[where+1] - begin
    first = widths.cumsum()-widths
    gather = np.repeat(begin-first, widths) + np.arange(widths.sum())
    matches = words[gather]
    counts = matches >> 5
    total = np.add.reduceat(counts, first, dtype=np.uint64)
    correct = (matches & 31) == np.repeat(target[found], widths)
    hit = np.add.reduceat(counts * correct, first, dtype=np.uint64)
    return found, total, widths, hit


def predict(image, rows, batch=512):
    """Score the last symbol of each nine-character row, with only the packed counts."""
    if not 1 <= batch <= 1024 or rows.dtype.kind not in 'iu' or rows.ndim != 2 or rows.shape[1] != 9:
        raise ValueError('Expected nine symbol IDs per row and a small batch')
    loss = np.empty(len(rows), np.float64)
    depth = np.full(len(rows), -1, np.int8)
    support = np.zeros(len(rows), np.uint64)
    for start in range(0, len(rows), batch):
        sl = slice(start, start+batch)
        x = rows[sl]
        if np.any(x >= SYMBOLS) or np.any(x < 0):
            raise ValueError('Invalid character')
        p = np.full(len(x), 1./SYMBOLS)
        context = np.zeros(len(x), '<u8')
        for length, keys, starts, words in levels(image):
            if length:
                context += x[:,8-length].astype('<u8') * SYMBOLS**(length-1)
            matched = lookup(keys, starts, words, context, x[:,8])
            if matched is None:
                continue
            locations, total, distinct, hits = matched
            mass = 8. * distinct
            p[locations] = (hits + mass*p[locations])/(total + mass)
            depth[sl][locations] = length
            if length == 8:
                support[sl][locations] = total
        if not (np.all(depth[sl] >= 0) and np.all(p > 0.) and np.all(p <= 1.)):
            raise ValueError('Invalid prediction')
        loss[sl] = -np.log2(p)
    return loss, depth, support

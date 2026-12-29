"""Task 00504. Fixed 64 × 64 × 64 byte clips, no labels or knowledge of the scene."""
from struct import pack, unpack_from
import zlib

import numpy as np

import cursor_patches as old
from priming_audit import require

ARMS = ("Full", "Zlib", "Stream", "Index")
DYNAMIC = 1 << 15
MASK, LITERALS = 4112, 6128


def encode(clip, arm):
    require(clip.shape == (64, 64, 64) and clip.dtype == np.uint8, "Wrong format")
    if arm == "Full":
        raw, n = old.packet(np.arange(16, dtype="u1"), clip.reshape(16, 4, 64, 64))
        return raw[:n]
    if arm == "Zlib":
        return zlib.compress(clip.tobytes(), 6)
    require(arm in ("Stream", "Index"), "Unknown format")
    # Scan one spatial address at a time. Only intern the start of each run.
    x = old.tiles(clip).transpose(1, 0, 2)
    take = np.ones((256, 64), bool)
    take[:, 1:] = (x[:, 1:] != x[:, :-1]).any(axis=2)
    stamps = np.nonzero(take)[1].tolist()
    entries = x[take].tobytes()
    palette, head, body = {}, bytearray(), bytearray()
    j = 0
    for size in take.sum(1).tolist():
        values = []
        for k in range(j, j+size):
            block = entries[16*k:16*k+16]
            values.append(palette.setdefault(block, len(palette)))
        if size == 1:
            head += pack("<H", values[0])
        else:
            if arm == "Index":
                head += pack("<H", DYNAMIC + len(body)//3)
                body += pack("<BH", size-1, values[0])
            else:
                head += pack("<HB", DYNAMIC + values[0], size-1)
            target = body if arm == "Index" else head
            for k in range(1, size):
                target += pack("<BH", stamps[j+k], values[k])
        j += size
    return bytes(head + body) + b"".join(reversed(palette))


def bundle(records):
    """Each byte offset includes the record table. The final boundary is explicit."""
    offsets = np.cumsum([4*(len(records)+1), *map(len, records)], dtype=np.int64)
    require(offsets[-1] < 2**32, "File too large")
    return offsets.astype("<u4").tobytes()+b"".join(records)


def bounds(data, n):
    offsets = np.frombuffer(data, dtype="<u4", count=n+1)
    require(offsets[0] == 4*(n+1) and offsets[-1] == len(data)
            and (offsets[1:] > offsets[:-1]).all(), "Damaged file offsets")
    return offsets.astype(np.int64)


def record(data, i):
    """Lookup after whole-file validation. No slice of the packet is copied."""
    start, stop = unpack_from("<II", data, 4*i)
    require(4*(i+2) <= start < stop <= len(data), "Invalid record")
    return memoryview(data)[start:stop]


def decode(payload, arm):
    """Full round trip and structural checks. No state is retained for later reads."""
    if arm == "Full":
        n = int.from_bytes(payload[MASK:LITERALS], "little").bit_count()
        require(len(payload) == LITERALS+16*n, "Invalid Full length")
        ids, frames = old.unpack(bytes(payload).ljust(65552, b"\0"), 16)
        require(ids.tolist() == list(range(16)), "Invalid frame order")
        return frames.reshape(64, 64, 64)
    if arm == "Zlib":
        dec = zlib.decompressobj()
        raw = dec.decompress(payload, 64**3+1)
        require(len(raw) == 64**3 and dec.eof and not dec.unused_data, "Invalid zlib stream")
        return np.frombuffer(raw, np.uint8).reshape(64, 64, 64)
    require(arm in ("Index", "Stream"), "Unknown format")
    # offset locates the next change list in Index, the next entry in Stream.
    offset = 512 if arm == "Index" else 0
    ids = np.empty((256, 64), np.uint16)
    order = {}
    for j in range(256):
        pos = 2*j if arm == "Index" else offset
        require(pos+2 <= len(payload), "Incomplete address")
        code = unpack_from("<H", payload, pos)[0]
        initial = code % DYNAMIC
        count = 0
        if code >= DYNAMIC:
            require(offset+3 <= len(payload), "Truncated run")
            if arm == "Index":
                require(offset == 512+3*initial, "Aliased change address")
                count, initial = unpack_from("<BH", payload, offset)
            else:
                count = payload[offset+2]
            require(1 <= count <= 63 and offset+3*(count+1) <= len(payload), "Invalid count")
        elif arm == "Stream":
            offset+=2
        order[initial] = None
        last, value = 0, initial
        for k in range(1, count+1):
            time, new = unpack_from("<BH", payload, offset+3*k)
            require(last < time < 64 and value != new, "Noncanonical change")
            ids[j, last:time] = value
            order[new] = None
            last, value = time, new
        ids[j, last:] = value
        if count:
            offset+=3*(count+1)
    require(list(order) == list(range(len(order))) and offset+16*len(order) == len(payload),
            "Invalid dictionary extent")
    book = np.frombuffer(payload, "u1", offset=offset).reshape(-1, 16)[::-1]
    require(len({x.tobytes() for x in book}) == len(book), "Duplicate dictionary entry")
    return old.images(book[ids.T])


class Meter:
    """Count all explicit packet reads, including repeated reads. No global cache."""
    def __init__(self, data):
        self.data = data
        self.n = 8  # two uint32 record offsets from record()

    def byte(self, i):
        self.n+=1
        return self.data[i]

    def short(self, i):
        self.n+=2
        return unpack_from("<H", self.data, i)[0]

    def take(self, i, count):
        self.n+=count
        return bytes(self.data[i:i+count])


def latest(m, base, changes, time):
    """First record is implicit time zero. Each later time occupies one byte."""
    low, high = 0, changes+1
    while low+1 < high:
        mid = (low+high)//2
        if m.byte(base+3*mid) <= time:
            low = mid
        else:
            high = mid
    return low


def references(m, arm, time, ids):
    if arm == "Index":
        for j in ids:
            code = m.short(2*j)
            if code >= DYNAMIC:
                p = 512+3*(code-DYNAMIC)
                k = latest(m, p, m.byte(p), time)
                code = m.short(p+3*k+1)
            yield code
    else:
        requested = set(ids)
        p = 0
        for j in range(ids[-1]+1):
            high = m.byte(p+1)
            count = m.byte(p+2) if high >= 128 else 0
            if j in requested:
                k = latest(m, p, count, time)
                yield m.short(p+3*k+1) if k else m.byte(p)+256*(high % 128)
            p += 3*(count+1) if count else 2


def full_lookup(m, time, ids):
    """Read only the necessary span of masks. Popcount from the closer archive end."""
    frame = m.byte(time//4)*4+time%4
    changed = 0
    if frame:
        first = (frame-1)*32+ids[0]//8
        last = (frame-1)*32+ids[-1]//8+1
        bits = int.from_bytes(m.take(MASK+first, last-first), "little")
        local = [(j-8*(ids[0]//8)) for j in ids]
        changed = sum((bits>>k)&1 for k in local)
    if changed:
        trailing = LITERALS-MASK-last
        if first <= trailing:
            preceding = int.from_bytes(m.take(MASK, first), "little").bit_count()
        else:
            tail = int.from_bytes(m.take(MASK+last, trailing), "little").bit_count()
            preceding = (len(m.data)-LITERALS)//16-tail-bits.bit_count()
    for i,j in enumerate(ids):
        if changed and (bits>>local[i])&1:
            rank = preceding+(bits % (1 << local[i])).bit_count()
            yield m.take(LITERALS+16*rank, 16)
        else:
            anchor = 16+256*(j//16)+4*(j%16)
            yield b"".join(m.take(anchor+64*r, 4) for r in range(4))


def query(data, arm, i, time, ids):
    """One cold application query on a validated, memory-resident archive."""
    require(0 <= time < 64 and ids and min(ids) >= 0 and max(ids) < 256 and
            tuple(ids) == tuple(sorted(set(ids))), "Expect ordered distinct addresses")
    m = Meter(record(data, i))
    if arm == "Full":
        raw = b"".join(full_lookup(m, time, ids))
    elif arm == "Zlib":
        x = np.frombuffer(zlib.decompress(m.take(0, len(m.data))), "u1").reshape(64, 64, 64)
        raw = b"".join(x[time, j//16*4:j//16*4+4, j%16*4:j%16*4+4].tobytes() for j in ids)
    else:
        require(arm in ("Index", "Stream"), "Unknown format")
        cache, pieces = {}, []
        for code in references(m, arm, time, ids):
            if code not in cache:
                cache[code] = m.take(len(m.data)-16*(1+code), 16)
            pieces.append(cache[code])
        raw = b"".join(pieces)
    require(len(raw) == 16*len(ids), "Truncated answer")
    return raw, m.n

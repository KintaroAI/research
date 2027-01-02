"""F658. Score frozen CAPG links against another bank of float32 keys.

The construction snapshot is read only. Crossed cells use a private copy
with every cached edge distance recomputed, so the unmodified CAPG loader
and its native audit still check all records. The copy is removed after
opening. The public interface exposes a query function only.
"""
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .audit import require
from .cap_index import Index
from .deferred import query
from .edge_geometry import HEADER, U32
from .graph_audit import digest, distances
from .graph_index import LIMIT, WIDTH


def _layout(path,n,offsets=False):
    """Hash header, per-node heights, list sizes and every ID in stored order.

    Optionally locate the vector and cached-score fields in 32-bit words.
    Header seed, entry and level count are part of the graph identity.
    """
    with Path(path).open("rb",buffering=1<<20) as f:
        def read(count):
            b = f.read(count)
            require(len(b)==count,"short CAPG record")
            return b

        header = read(HEADER.size)
        magic,version,size,seed,levels,entry,edges = HEADER.unpack(header)
        require(magic==b"CAPG" and version==1 and size==n and 1<=n<=LIMIT and
                seed==624 and 1<=levels<=5 and entry<n and edges<=n*(30+16*(levels-1)),
                "CAPG header")
        h = sha256(header)
        if offsets:
            vectors = np.empty(n,np.int32)
            source,slots = np.empty((2,edges),np.int32)
            relative = np.arange(1,60,2,dtype=np.int32)
        used = 0
        for i in range(n):
            if offsets:
                vectors[i] = f.tell()//4
            f.seek(4*WIDTH,1)
            height = read(4)
            h.update(height)
            top, = U32.unpack(height)
            require(top<levels,"CAPG height")
            for level in range(top+1):
                length = read(4)
                h.update(length)
                degree, = U32.unpack(length)
                require(degree<=(16 if level else 30) and used+degree<=edges,"CAPG degree")
                if offsets:
                    source[used:used+degree] = i
                    slots[used:used+degree] = f.tell()//4+relative[:degree]
                links = read(8*degree)
                h.update(np.frombuffer(links,dtype="<u4")[::2].tobytes())
                used += degree
        require(used==edges and not f.read(1),"CAPG length")
    return h.hexdigest(),(vectors,source,slots) if offsets else None


def topology_digest(path,n):
    return _layout(path,n)[0]


def _replace(path,keys,offsets):
    """Only for an unpublished temporary copy. Preserve every link and its order."""
    vectors,source,slots = offsets
    words = np.memmap(path,dtype="<u4",mode="r+")
    raw = keys.view("<u4")
    for i,start in enumerate(vectors):
        words[start:start+WIDTH] = raw[i]
    scores = words.view("<f4")
    for start in range(0,len(slots),2048):
        section = slice(start,start+2048)
        positions = slots[section]
        # Each serialized edge contains its target ID then its float32 score.
        left,right = source[section],words[positions-1]
        scores[positions] = distances(keys[left],keys[right])
    words.flush()
    return len(slots)


@contextmanager
def frozen(out,snapshot_path,build_rows,score_rows):
    """Yield (search, info) with search(q, policy="Deferred", limit=None).

    Both matrices are in arrival order. Charge the cache refresh to setup
    separately from construction, query work and the native audit passes.
    """
    start = perf_counter()
    path = Path(snapshot_path)
    n = len(build_rows)
    for matrix in (build_rows,score_rows):
        require(isinstance(matrix,np.ndarray) and matrix.dtype==np.float32 and
                matrix.shape==(n,WIDTH) and matrix.flags.aligned and matrix.flags.c_contiguous and
                0<n<=LIMIT and np.isfinite(matrix).all(),"expected finite float32 key table")
    build_id,score_id = (sha256(m).hexdigest() for m in (build_rows,score_rows))
    crossed = build_id!=score_id
    original = digest(path)
    with closing(Index(out,n,path=path)) as source:
        require(source.n==source.stats["capacity"]==n,"snapshot must be full")
        before = source.audit(build_rows)
        stats = source.stats
    topology,offsets = _layout(path,n,crossed)
    refresh,seconds = 0,0.
    with TemporaryDirectory(dir=out) as scratch:
        current = path
        if crossed:
            then = perf_counter()
            current = Path(scratch)/"query.bin"
            copyfile(path,current)
            refresh = _replace(current,score_rows,offsets)
            seconds = perf_counter()-then
            require(refresh==stats["edges"] and topology_digest(current,n)==topology,
                    "changed graph topology")
            del offsets
        expanded = digest(current) if crossed else original
        tree = Index(out,n,path=current)
    with closing(tree):
        after = tree.audit(score_rows)
        loaded = tree.stats
        require(loaded["capacity"]==tree.n==n and
                all(v==loaded[k] for k,v in stats.items() if k!="setup_ns") and
                before["checked"]==after["checked"]==stats["edges"] and
                before["reachable"]==after["reachable"]==n,"read-only graph audit")
        info = dict(source_sha256=original,expanded_sha256=expanded,topology_digest=topology,
                    build_keys_sha256=build_id,score_keys_sha256=score_id,
                    build_rows=n,expanded_rows=tree.n,expanded_vector_bytes=score_rows.nbytes,
                    stats=loaded,construction_audit=before,loaded_audit=after,
                    refresh_scores=refresh,refresh_seconds=seconds,
                    temporary_bytes=loaded["size_bytes"] if crossed else 0,
                    setup_seconds=perf_counter()-start)

        def search(q,policy="Deferred",limit=None):
            return query(tree,q,policy,limit)

        yield search,info
        require(tree.stats==loaded and digest(path)==original,"source or graph changed")

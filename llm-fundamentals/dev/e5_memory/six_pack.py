"""F663. Convert a full CAPG snapshot to and from a standalone SIX6 image.

Each CAPG v1 float32 vector becomes one little-endian float32 scale followed
by 576 packed bytes. Heights, lists, IDs, distances and their order are copied.
The persistent image contains every key needed for a native restore.
"""
from contextlib import closing
from json import dumps,loads
from pathlib import Path
from resource import RUSAGE_SELF,getrusage
from shutil import copyfile
from subprocess import check_output
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .audit import load,require,save
from .cap_index import Index
from .edge_geometry import HEADER
from .graph_audit import digest
from .graph_index import LIMIT,WIDTH
from .packed_walk import _links,_read,_rss
from .six_keys import PACKED,STRIDE,decode,encode,independent
from .walk_keys import topology_digest


MAGIC = b"SIX6"
BLOCK = 1024


def _copy(src,dst,table):
    packing = table is not None
    before,after = (b"CAPG",MAGIC) if packing else (MAGIC,b"CAPG")
    raw = _read(src,HEADER.size)
    tag,version,n,seed,layers,entry,edges = HEADER.unpack(raw)
    require(tag==before and version==1 and 0<n<=LIMIT and seed==624 and entry<n
            and 1<=layers<=5 and edges<=n*(30+16*(layers-1)),"invalid graph header")
    dst.write(after+raw[4:])
    if packing:
        require(table.keys()=={"scale","values"} and table["scale"].shape==(n,) and
                table["values"].shape==(n,PACKED),"payload coverage")
    seen = 0
    for start in range(0,n,BLOCK):
        stop = min(start+BLOCK,n)
        if packing:
            data = {k:v[start:stop] for k,v in table.items()}
            rows = independent(data)
            for i,row in enumerate(rows):
                require(row.tobytes()==_read(src,4*WIDTH),(start+i,"wrong build row"))
                dst.write(data["scale"][i].tobytes())
                dst.write(data["values"][i].tobytes())
                links,count = _links(src,layers)
                dst.write(links)
                seen += count
        else:
            block = np.empty((stop-start,STRIDE),np.uint8)
            metadata = []
            for slot in block:
                slot[:] = np.frombuffer(_read(src,STRIDE),np.uint8)
                links,count = _links(src,layers)
                metadata.append(links)
                seen += count
            scale = block[:,:4].view("<f4").reshape(-1)
            rows = decode(dict(scale=scale,values=block[:,4:]))
            require(np.all(np.abs(np.linalg.norm(rows.astype(float),axis=1)-1.)<1.e-5),
                    "invalid graph key")
            for row,links in zip(rows,metadata,strict=True):
                dst.write(row.tobytes())
                dst.write(links)
    require(seen==edges and not src.read(1),"edge count or trailing graph data")
    return n,edges


def _convert(source,target,table=None):
    require(sys.byteorder=="little","little-endian CAPG required")
    target = Path(target)
    with Path(source).open("rb",buffering=1<<20) as src,target.open("xb",buffering=1<<20) as dst:
        try:
            result = _copy(src,dst,table)
            dst.flush()
            return result
        except BaseException:
            target.unlink(missing_ok=True)
            raise


def pack(snapshot,payload_file,target):
    """Require a bitwise match to the decoded key in every graph position."""
    with np.load(payload_file,allow_pickle=False) as data:
        return _convert(snapshot,target,dict(data))


def expand(image,target):
    """The only input to the expansion is the SIX6 image."""
    return _convert(image,target)


def inspect(folder):
    """In a new process, expand to a temporary snapshot and run the native loader."""
    start = perf_counter()
    with TemporaryDirectory(dir=folder) as d:
        path = Path(d)/"rebuilt.bin"
        n,edges = expand(folder/"compact.bin",path)
        elapsed = perf_counter()-start
        rebuilt = digest(path)
        topology = topology_digest(path,n)
        before = _rss()
        then = perf_counter()
        with closing(Index(folder,n,path=path)) as tree:
            stats = tree.stats
            duration = perf_counter()-then
            after = _rss()
            peak = getrusage(RUSAGE_SELF).ru_maxrss*1024
            require(tree.n==stats["capacity"]==n and stats["edges"]==edges and
                    stats["size_bytes"]==path.stat().st_size,"native graph reload")
        return dict(restored_sha256=rebuilt,topology_digest=topology,restore_seconds=elapsed,
                    load_seconds=duration,peak_rss_bytes=peak,rss_before_load=before,rss_after_load=after,
                    graph_allocated_bytes=stats["allocated_bytes"],graph_scratch_bytes=stats["scratch_bytes"])


def run(out,n=LIMIT):
    key = f"Quant/snapshot_{n}.bin"
    graph = out/key
    packed = out/"Quant/compact.bin"
    replay = load(out/"replay.json")
    files = {f:digest(out/f) for f in (key,"six.npz","replay.json","cap.so","cap_build.json")}
    require(files[key]==replay["files"][key] and not (out/"packed.json").exists(),"source or output")
    start = perf_counter()
    actual,edges = pack(graph,out/"six.npz",packed)
    elapsed = perf_counter()-start
    plain,small = graph.stat().st_size,packed.stat().st_size
    require(n==actual and small==plain-n*(4*WIDTH-STRIDE),"SIX6 image size")
    files["Quant/compact.bin"] = digest(packed)
    with TemporaryDirectory(dir=out) as folder:
        clean = Path(folder)
        for f in ("cap.so","cap_build.json"):
            copyfile(out/f,clean/f)
        copyfile(packed,clean/"compact.bin")
        result = loads(check_output([sys.executable,"-B","-m","e5_memory.six_pack",
                                    "--inspect",str(clean.resolve())],text=True))
    require(result["restored_sha256"]==files[key] and
            result["topology_digest"]==topology_digest(graph,n) and
            all(digest(out/f)==v for f,v in files.items()),"restore mismatch or input drift")
    report = dict(files=files,n=n,edges=edges,packed_bytes=small,expanded_bytes=plain,
                  payload_bytes=n*STRIDE,metadata_bytes=small-n*STRIDE,cached_distance_bytes=4*edges,
                  expanded_vector_bytes=n*4*WIDTH,bytes_saved=plain-small,ratio=small/plain,
                  compact_sha256=files["Quant/compact.bin"],pack_seconds=elapsed,**result)
    save(out/"packed.json",report)
    print("SIX6 image",small,"expanded CAPG",plain,"native graph",report["graph_allocated_bytes"])
    return report


def fixtures(out):
    """Exercise a small graph and three broken inputs using an admitted native library."""
    n = 96
    rng = np.random.default_rng(663)
    vectors = rng.standard_normal((n,WIDTH),dtype=np.float32)
    vectors /= np.linalg.norm(vectors,axis=1,keepdims=True)
    payload = encode(vectors)
    keys = decode(payload)
    with TemporaryDirectory(dir=out) as root:
        root = Path(root)
        source,archive,small,copy = (root/f for f in ("source.bin","six.npz","compact.bin","copy.bin"))
        with closing(Index(out,n)) as graph:
            for i,v in enumerate(keys):
                graph.add(i,v)
            graph.save(source)
        np.savez(archive,**payload)
        a = pack(source,archive,small)
        require(a==expand(small,copy) and a[0]==n and
                source.stat().st_size-small.stat().st_size==2492*n and
                digest(source)==digest(copy),"SIX6 round trip")
        with closing(Index(out,n,path=copy)) as graph:
            require(graph.audit(keys)["reachable"]==n,"restored graph")
        data = bytearray(small.read_bytes())
        broken = root/"broken.bin"
        target = root/"invalid.bin"
        np.savez(archive,**{k:v[::-1] for k,v in payload.items()})
        for failure in ("placement","truncated","reserved"):
            try:
                if failure=="placement":
                    pack(source,archive,target)
                else:
                    if failure=="truncated":
                        broken.write_bytes(data[:-1])
                    else:
                        data[HEADER.size+4] = 32
                        broken.write_bytes(data)
                    expand(broken,target)
            except ValueError:
                require(not target.exists(),"partial graph artifact")
            else:
                raise ValueError(("corrupt graph accepted",failure))
    return dict(records=n,restored=1,corrupted=3)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--inspect":
        print(dumps(inspect(Path(sys.argv[2])),allow_nan=False))
    elif len(sys.argv)==2:
        run(Path(sys.argv[1]))
    else:
        sys.exit("usage: python -m e5_memory.six_pack OUT")

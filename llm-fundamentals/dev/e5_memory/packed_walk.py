"""F658 standalone graph image and measured expansion into a native CAPG.

NIB4 version 1 uses the CAPG v1 little-endian header with magic NIB4.
Each 768-float row becomes a float32 scale followed by 384 F634 bytes.
All height fields, lists, directed IDs and cached scores remain verbatim.
No codebook, source vectors, row map or auxiliary index is needed to expand.
"""
from contextlib import closing
from json import dumps, loads
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from shutil import copyfile
from subprocess import check_output
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .audit import load, require, save
from .cap_index import Index
from .codes import decode
from .codes_audit import decode as independent
from .edge_geometry import HEADER, U32
from .graph_audit import digest
from .graph_index import LIMIT, WIDTH
from .walk_keys import topology_digest


STRIDE = 4+WIDTH//2
BLOCK = 1024


def _read(stream,n):
    data = stream.read(n)
    require(len(data)==n,"short graph image")
    return data


def _links(stream,layers):
    header = _read(stream,4)
    h, = U32.unpack(header)
    require(h<layers,"node height")
    data = bytearray(header)
    count = 0
    for l in range(h+1):
        size = _read(stream,4)
        d, = U32.unpack(size)
        require(d<=(16 if l else 30),"node degree")
        data += size
        data += _read(stream,8*d)
        count += d
    return data,count


def _convert(source,target,table=None):
    packing = table is not None
    before,after = (b"CAPG",b"NIB4") if packing else (b"NIB4",b"CAPG")
    require(sys.byteorder=="little","little-endian CAPG required")
    with Path(source).open("rb",buffering=1<<20) as src, Path(target).open("xb",buffering=1<<20) as dst:
        tag,version,n,seed,layers,entry,edges = HEADER.unpack(_read(src,HEADER.size))
        require(tag==before and version==1 and 0<n<=LIMIT and seed==624 and entry<n and
                1<=layers<=5 and edges<=n*(30+16*(layers-1)),"graph image header")
        dst.write(HEADER.pack(after,version,n,seed,layers,entry,edges))
        if packing:
            require(table.keys()=={"scale","values"} and table["scale"].shape==(n,) and
                    table["scale"].dtype==np.float32 and table["values"].dtype==np.uint8 and
                    table["values"].shape==(n,WIDTH//2),"Nibble payload shape")
        seen = 0
        for start in range(0,n,BLOCK):
            stop = min(n,start+BLOCK)
            if packing:
                block = {k:v[start:stop] for k,v in table.items()}
                x,dictionary = independent(block,{})
                require(dictionary==0,"unexpected dictionary")
            else:
                links = []
                block = dict(scale=np.empty(stop-start,np.float32),
                             values=np.empty((stop-start,WIDTH//2),np.uint8))
            for i in range(stop-start):
                if packing:
                    require(_read(src,4*WIDTH)==x[i].tobytes(),(start+i,"source key differs"))
                    dst.write(block["scale"][i].tobytes())
                    dst.write(block["values"][i].tobytes())
                else:
                    block["scale"][i] = np.frombuffer(_read(src,4),"<f4")[0]
                    block["values"][i] = np.frombuffer(_read(src,WIDTH//2),np.uint8)
                data,count = _links(src,layers)
                seen += count
                if packing:
                    dst.write(data)
                else:
                    links.append(data)
            if not packing:
                x = decode(block,"Nibble",{})
                require(np.all(np.abs(np.linalg.norm(x.astype(float),axis=1)-1)<1.e-5),
                        "invalid reconstructed norms")
                for row,data in zip(x,links,strict=True):
                    dst.write(row.tobytes())
                    dst.write(data)
        require(seen==edges and not src.read(1),"edge count or trailing bytes")
    return n,edges


def pack(snapshot,payload_file,target):
    """Write a compact image only if all payloads decode to the stored build rows."""
    with np.load(payload_file,allow_pickle=False) as data:
        return _convert(snapshot,target,dict(data))


def expand(image,target):
    """Restore a fresh CAPG from the single NIB4 file. Native load audits its links."""
    return _convert(image,target)


def _rss():
    line = next(s for s in Path("/proc/self/status").read_text().splitlines() if s.startswith("VmRSS:"))
    return int(line.split()[1])*1024


def inspect(folder):
    """Run in a fresh process with the library and NIB4 image only."""
    image = folder/"compact.bin"
    start = perf_counter()
    with TemporaryDirectory(dir=folder) as d:
        path = Path(d)/"rebuilt.bin"
        n,edges = expand(image,path)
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
                    stats["size_bytes"]==path.stat().st_size,"native restore")
        return dict(restored_sha256=rebuilt,topology_digest=topology,restore_seconds=elapsed,
                    load_seconds=duration,peak_rss_bytes=peak,rss_before_load=before,rss_after_load=after,
                    graph_allocated_bytes=stats["allocated_bytes"],graph_scratch_bytes=stats["scratch_bytes"])


def run(out):
    key = f"Quant/snapshot_{LIMIT}.bin"
    graph = out/key
    packed = out/"Quant/compact.bin"
    replay = load(out/"replay.json")
    files = {f:digest(out/f) for f in (key,"nibble.npz","replay.json","cap.so","cap_build.json")}
    require(files[key]==replay["files"][key] and not (out/"packed.json").exists(),"source or output")
    then = perf_counter()
    n,edges = pack(graph,out/"nibble.npz",packed)
    elapsed = perf_counter()-then
    plain,small = graph.stat().st_size,packed.stat().st_size
    require(n==LIMIT and small==plain-n*(4*WIDTH-STRIDE),"standalone image size")
    files["Quant/compact.bin"] = digest(packed)
    with TemporaryDirectory(dir=out) as folder:
        clean = Path(folder)
        for f in ("cap.so","cap_build.json"):
            copyfile(out/f,clean/f)
        copyfile(packed,clean/"compact.bin")
        result = loads(check_output([sys.executable,"-B","-m","e5_memory.packed_walk",
                                    "--inspect",str(clean.resolve())],text=True))
    require(result["restored_sha256"]==files[key] and
            result["topology_digest"]==topology_digest(graph,n) and
            all(digest(out/f)==v for f,v in files.items()),"restore mismatch or source drift")
    report = dict(files=files,n=n,edges=edges,packed_bytes=small,expanded_bytes=plain,
                  payload_bytes=n*STRIDE,metadata_bytes=small-n*STRIDE,cached_distance_bytes=4*edges,
                  expanded_vector_bytes=n*4*WIDTH,bytes_saved=plain-small,ratio=small/plain,
                  compact_sha256=files["Quant/compact.bin"],pack_seconds=elapsed,**result)
    save(out/"packed.json",report)
    print("NIB4 image",small,"expanded CAPG",plain,"native graph",report["graph_allocated_bytes"])


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--inspect":
        print(dumps(inspect(Path(sys.argv[2])),allow_nan=False))
    elif len(sys.argv)==2:
        run(Path(sys.argv[1]))
    else:
        sys.exit("usage: python -m e5_memory.packed_walk OUT")

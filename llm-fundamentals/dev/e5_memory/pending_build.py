"""Build the read-only F649 search extension and check original and extended AVX counts."""
from pathlib import Path
from shutil import copyfile, copytree
from subprocess import check_output, run
import sys
import tarfile
from tempfile import TemporaryDirectory

from .audit import require, save
from .graph_build import FLAGS, HERE as GRAPH_DIR, KERNEL, SHA256
from .edge_build import PINS
from .model import digest

HERE = Path(__file__).resolve().parent


def build(out, archive):
    require(digest(archive) == SHA256, "expected F631 hnswlib 0.8.0 archive")
    require("avx2" in Path("/proc/cpuinfo").read_text().split(), "AVX2 required")
    require(all(digest(GRAPH_DIR/f) == pin for f,pin in PINS.items()), "F639 source changed")
    out.mkdir(exist_ok=True,parents=True)
    lib = out/"cap.so"
    require(not lib.exists() and not (out/"cap_build.json").exists(), "fresh build required")
    shared = ["-fPIC", "-shared"]
    with TemporaryDirectory(dir=out) as folder:
        root = Path(folder)
        with tarfile.open(archive,"r:gz") as source:
            source.extractall(root,filter="data")
        stock = root/"hnswlib-0.8.0"
        run(["g++", *FLAGS, *shared, "-I", stock, "-I", GRAPH_DIR,
             HERE/"pending.cpp", "-o", root/"cap.so"],check=True)
        check = root/"crosscheck"
        copytree(stock/"hnswlib",check/"hnswlib")
        header = check/"hnswlib"/"space_ip.h"
        text = header.read_text()
        signature = KERNEL+"(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {"
        require(text.count(signature)==1, "unexpected kernel definition")
        header.write_text(text.replace(signature,signature+"\n    ++::kernel_calls;"))
        run(["g++", *FLAGS, "-I", check, "-I", GRAPH_DIR,
             GRAPH_DIR/"cap_probe.cpp", "-o", root/"probe"],check=True)
        result = check_output([root/"probe"],text=True).split()
        adds,queries,writes,reads,repair,checked,resets = map(int,result)
        require((adds,queries,resets)==(512,49,65537) and writes>repair>0 and reads>0 and
                checked>0, "independent kernel probe")
        run(["g++", *FLAGS, "-I", check, "-I", GRAPH_DIR,
             HERE/"pending_probe.cpp", "-o", root/"pending"],check=True)
        keys = "streams queries prefixes chain shift cut tie kernel_calls pending_bytes".split()
        values = list(map(int,check_output([root/"pending"],text=True).split()))
        pending = dict(zip(keys,values,strict=True))
        require(values[:7]==[1,128,256,1,1,1,1] and min(values[-2:])>0, "pending probes")
        copyfile(root/"cap.so",lib)
    sources = {f:digest(HERE/f) for f in ("pending.cpp","pending_probe.cpp",
                                        "pending_build.py","pending.py")}
    sources.update({f:digest(GRAPH_DIR/f) for f in (*PINS,"cap_build.py","edge_build.py")})
    info = dict(archive_sha256=SHA256,sha256=digest(lib),version="0.8.0",
                compiler=check_output(["g++","--version"],text=True).splitlines()[0],
                flags=FLAGS+shared, kernel=KERNEL, sources=sources, insertions=adds,
                queries=queries, insert_calls=writes, query_calls=reads, repair_calls=repair,
                edges_checked=checked, reset_queries=resets, pending=pending)
    save(out/"cap_build.json",info)
    print(info,flush=True)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))

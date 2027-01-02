"""Compile against the F631 archive. Cross-check the distance counter inside AVX."""
from pathlib import Path
from shutil import copyfile, copytree
from subprocess import check_output, run
import sys
import tarfile
from tempfile import TemporaryDirectory

from .audit import require, save
from .graph_build import FLAGS, HERE as GRAPH_DIR, KERNEL, SHA256
from .model import digest

HERE = Path(__file__).resolve().parent


def build(out, archive):
    require(digest(archive) == SHA256, "expected F631 hnswlib 0.8.0 archive")
    require("avx2" in Path("/proc/cpuinfo").read_text().split(), "AVX2 required")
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
             HERE/"cap_index.cpp", "-o", root/"cap.so"],check=True)
        check = root/"crosscheck"
        copytree(stock/"hnswlib",check/"hnswlib")
        header = check/"hnswlib"/"space_ip.h"
        text = header.read_text()
        signature = KERNEL+"(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {"
        require(text.count(signature)==1, "unexpected kernel definition")
        header.write_text(text.replace(signature,signature+"\n    ++::kernel_calls;"))
        run(["g++", *FLAGS, "-I", check, "-I", GRAPH_DIR,
             HERE/"cap_probe.cpp", "-o", root/"probe"],check=True)
        result = check_output([root/"probe"],text=True).split()
        adds,queries,writes,reads,repair,checked,resets = map(int,result)
        require((adds,queries,resets)==(512,49,65537) and writes>repair>0 and reads>0 and
                checked>0, "independent kernel probe")
        copyfile(root/"cap.so",lib)
    sources = {f:digest(HERE/f) for f in ("cap_index.cpp", "cap_index.hpp", "cap_probe.cpp",
                                        "cap_build.py", "cap_index.py")}
    sources.update({f:digest(GRAPH_DIR/f) for f in ("graph_counter.hpp", "graph_index.py",
                                                   "graph_build.py")})
    info = dict(archive_sha256=SHA256,sha256=digest(lib),version="0.8.0",
                compiler=check_output(["g++","--version"],text=True).splitlines()[0],
                flags=FLAGS+shared, kernel=KERNEL, sources=sources, insertions=adds,
                queries=queries, insert_calls=writes, query_calls=reads, repair_calls=repair,
                edges_checked=checked, reset_queries=resets)
    save(out/"cap_build.json",info)
    print(info,flush=True)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))

"""Build F631's serial graph library and separately check its distance accounting."""
from pathlib import Path
from shutil import copyfile, copytree
from subprocess import check_output, run
import sys
import tarfile
from tempfile import TemporaryDirectory

from .audit import require, save
from .model import digest

SHA256 = "cb6d037eedebb34a7134e7dc78966441dfd04c9cf5ee93911be911ced951c44c"
FLAGS = ["-std=c++17", "-O3", "-mavx2", "-ffp-contract=off", "-pthread"]
HERE = Path(__file__).resolve().parent
KERNEL = "InnerProductDistanceSIMD16ExtAVX"


def build(out, archive):
    require(digest(archive) == SHA256, "expected hnswlib 0.8.0 source archive")
    require("avx2" in Path("/proc/cpuinfo").read_text().split(), "requires AVX2 CPU")
    out.mkdir(exist_ok=True, parents=True)
    lib = out/"graph.so"
    require(not lib.exists() and not (out/"build.json").exists(), "fresh build required")
    with TemporaryDirectory() as folder:
        root = Path(folder)
        with tarfile.open(archive, "r:gz") as source:
            source.extractall(root, filter="data")
        stock = root/"hnswlib-0.8.0"
        shared = ["-fPIC", "-shared"]
        run(["g++", *FLAGS, *shared, "-I", stock, HERE/"graph_index.cpp",
             "-o", root/"graph.so"], check=True)

        # The production library above sees only stock headers. The probe
        # increments a second counter inside the AVX implementation itself.
        probe = root/"crosscheck"
        copytree(stock/"hnswlib", probe/"hnswlib")
        header = probe/"hnswlib"/"space_ip.h"
        text = header.read_text()
        signature = KERNEL+"(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {"
        require(text.count(signature) == 1, "unexpected kernel definition")
        header.write_text(text.replace(signature, signature+"\n    ++::kernel_calls;"))
        run(["g++", *FLAGS, "-I", probe, HERE/"graph_probe.cpp", "-o", root/"probe"], check=True)
        result = check_output([root/"probe"], text=True).split()
        inserts, queries, writes, reads = map(int, result)
        require((inserts, queries) == (512, 49) and writes > 0 and reads > 0, "kernel count probe")
        copyfile(root/"graph.so", lib)
    sources = ("graph_index.cpp", "graph_counter.hpp", "graph_probe.cpp",
               "graph_build.py", "graph_index.py")
    info = dict(archive_sha256=SHA256, sha256=digest(lib), version="0.8.0",
                compiler=check_output(["g++", "--version"], text=True).splitlines()[0],
                flags=FLAGS+shared, kernel=KERNEL, insertions=inserts, queries=queries,
                insert_calls=writes, query_calls=reads,
                sources={f: digest(HERE/f) for f in sources})
    save(out/"build.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))

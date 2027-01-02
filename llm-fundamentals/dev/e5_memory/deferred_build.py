"""F652. Compile all three edge schedules and run F639, F649 and F652 probes."""
from pathlib import Path
from shutil import copyfile, copytree
from subprocess import check_output, run
import sys
import tarfile
from tempfile import TemporaryDirectory

from .audit import require, save
from .edge_build import PINS
from .graph_build import FLAGS, HERE as GRAPH_DIR, KERNEL, SHA256
from .model import digest

HERE = Path(__file__).resolve().parent
F649 = {
    "pending.cpp":"8ed97233cae31cc9d5fec6493067a0884d0943ac6bdf20c921c102ced37d7afd",
    "pending_probe.cpp":"fefbfc157f1208204d958d237954261a6bfb7db9756f543fd3ef64f37bd203ac",
    "pending.py":"524d8f1dbe3c0abf17aa014ec01fb7ef8025f6eb367ae6766bab638b53c6364c",
}


def build(out,archive):
    require(digest(archive)==SHA256,"expected F631 hnswlib 0.8.0 archive")
    require("avx2" in Path("/proc/cpuinfo").read_text().split(),"AVX2 required")
    sources = {**PINS,**F649}
    require(all(digest(GRAPH_DIR/f)==h for f,h in sources.items()),"F639 or F649 source changed")
    sources.update({f:digest(GRAPH_DIR/f) for f in ("cap_build.py","edge_build.py")})
    sources.update({f:digest(HERE/f) for f in ("deferred.cpp","deferred_probe.cpp",
                                              "deferred_build.py","deferred.py")})
    out.mkdir(exist_ok=True,parents=True)
    lib = out/"cap.so"
    require(not lib.exists() and not (out/"cap_build.json").exists(),"fresh build required")
    shared = ["-fPIC","-shared"]
    with TemporaryDirectory(dir=out) as folder:
        root = Path(folder)
        with tarfile.open(archive,"r:gz") as source:
            source.extractall(root,filter="data")
        stock = root/"hnswlib-0.8.0"
        run(["g++",*FLAGS,*shared,"-I",stock,"-I",GRAPH_DIR,HERE/"deferred.cpp",
             "-o",root/"cap.so"],check=True)
        check = root/"crosscheck"
        copytree(stock/"hnswlib",check/"hnswlib")
        header = check/"hnswlib"/"space_ip.h"
        text = header.read_text()
        signature = KERNEL+"(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {"
        require(text.count(signature)==1,"unexpected kernel definition")
        header.write_text(text.replace(signature,signature+"\n    ++::kernel_calls;"))

        def probe(src):
            exe = root/src.stem
            run(["g++",*FLAGS,"-I",check,"-I",GRAPH_DIR,src,"-o",exe],check=True)
            return list(map(int,check_output([exe],text=True).split()))

        adds,queries,writes,reads,repair,checked,resets = probe(GRAPH_DIR/"cap_probe.cpp")
        require((adds,queries,resets)==(512,49,65537) and writes>repair>0 and reads>0 and
                checked>0,"independent kernel probe")
        keys = "streams queries prefixes chain shift cut tie kernel_calls pending_bytes".split()
        values = probe(GRAPH_DIR/"pending_probe.cpp")
        pending = dict(zip(keys,values,strict=True))
        require(values[:7]==[1,128,256,1,1,1,1] and values[-2]>0 and values[-1]==440,"F649 probes")
        keys = "queries policies chain cut duplicate bridge tie kernel_calls fifo_bytes".split()
        values = probe(HERE/"deferred_probe.cpp")
        deferred = dict(zip(keys,values,strict=True))
        require(values[:7]==[128,3,1,1,1,1,1] and values[-2]>0 and values[-1]==8088,"F652 probes")
        copyfile(root/"cap.so",lib)
    info = dict(archive_sha256=SHA256,sha256=digest(lib),version="0.8.0",
                compiler=check_output(["g++","--version"],text=True).splitlines()[0],
                flags=FLAGS+shared,kernel=KERNEL,sources=sources,insertions=adds,queries=queries,
                insert_calls=writes,query_calls=reads,repair_calls=repair,edges_checked=checked,
                reset_queries=resets,pending=pending,deferred=deferred)
    save(out/"cap_build.json",info)
    print(info,flush=True)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))

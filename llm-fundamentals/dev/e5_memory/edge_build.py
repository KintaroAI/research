"""Compile F642's single replacement rule against a private, pinned F639 copy."""
import ctypes as ct
from pathlib import Path
from shutil import copyfile, copytree
from subprocess import check_output, run
import sys
import tarfile
from tempfile import TemporaryDirectory

from .audit import require, save
from .graph_build import FLAGS, HERE as ORIGINAL, KERNEL, SHA256
from .model import digest

HERE = Path(__file__).resolve().parent
PINS = {
    "cap_index.hpp":"cf55b5b7afceda3b18cd0a8fe56a2e0968bba342ed27079dd675b39b9e41b6f3",
    "cap_index.cpp":"dab2fd3798b4b50f0669f5d2205c6350b18e12dc7067300e5c24684c7e81f244",
    "cap_probe.cpp":"f2acd0c901d80120d42bd417ec1db985d1adb23178bfac0cde319e816b3566f3",
    "cap_index.py":"80c11b19ce81644f86fd330eec2fb7fd744e2d28b86c510bb908ddcc7475e4c8",
    "cap_probe.py":"c7257751ad345b87ee2faee27f4966740e339ddeec87a433c39d905088e8986f",
    "graph_counter.hpp":"ba64e4a1de09d04b0d2b71ba387726fb6fb4d9b40de94c564d2baf3390e41d29",
    "graph_index.py":"22fc657f81e2984763951741b442f178928f43c5e71758804d9a193ca525dff4",
    "graph_build.py":"9a9535c98d053bc78b5f8956d90de0cff737e1504969df1923402404de770a0c",
}
METERS = ("base_offers","base_full","base_evictions","eligible_edges","eligible_lists",
          "changed","edge_checks","id_checks","leg_checks","victim_checks")
EXTRA = (*METERS,"max_id_checks","instrumentation_bytes")

# One per-operation scratch record per serial thread, accumulated independently
# for each open handle. Snapshot, base Index storage and cap_run ABI stay fixed.
RECORDER = r"""
struct Recorded : cap::Index {
    using Index::Index;
    Step totals{};
    uint64_t peak=0;
    void record() {
        for (size_t i=0; i<totals.size(); ++i) totals[i]+=step()[i];
        peak = std::max(peak,step()[ID_CHECKS]);
    }
};
static_assert(cap::Index::NUM_METERS==10);
extern "C" void cap_edge_stats(cap::Index* graph, uint64_t* out) {
    auto* h = static_cast<Recorded*>(graph);
    std::copy(h->totals.begin(),h->totals.end(),out);
    out[10]=h->peak;
    out[11]=sizeof(Recorded)-sizeof(cap::Index)+sizeof(cap::Index::Step);
}
"""


def stats(index):
    """Cumulative telemetry for writes through this handle, since creation or load."""
    read = index._lib.cap_edge_stats
    read.argtypes = ct.c_void_p,ct.POINTER(ct.c_uint64)
    read.restype = None
    data = (ct.c_uint64*len(EXTRA))()
    read(index._live,data)
    return dict(zip(EXTRA,data))


def overlay(folder):
    for name,value in PINS.items():
        require(digest(ORIGINAL/name)==value, ("changed baseline",name))
    h = (ORIGINAL/"cap_index.hpp").read_text()
    start,end = "    void store(Id id,", "    void publish(const float* q,"
    require(h.count(start)==h.count(end)==1 and h.index(start)<h.index(end), "store region")
    h = h[:h.index(start)]+(HERE/"edge_store.hpp").read_text()+"\n"+h[h.index(end):]
    (folder/"cap_index.hpp").write_text(h)
    cpp = (ORIGINAL/"cap_index.cpp").read_text()
    for before,after in (
        ('extern "C" {',RECORDER+'\nextern "C" {'),
        ("new cap::Index(","new Recorded("),
        ("delete h;","delete static_cast<Recorded*>(h);"),
        ("h->run(row,add!=0,limit,*answer,events);",
         "if (add) cap::Index::step()={}; h->run(row,add!=0,limit,*answer,events); "
         "if (add) static_cast<Recorded*>(h)->record();")):
        require(cpp.count(before)==1, ("instrumentation marker",before))
        cpp = cpp.replace(before,after)
    (folder/"cap_index.cpp").write_text(cpp)
    copyfile(ORIGINAL/"cap_probe.cpp",folder/"cap_probe.cpp")
    copyfile(HERE/"edge_probe.cpp",folder/"edge_probe.cpp")


def build(out, archive):
    require(digest(archive)==SHA256, "expected F631 hnswlib 0.8.0")
    require("avx2" in Path("/proc/cpuinfo").read_text().split(), "AVX2 required")
    out.mkdir(exist_ok=True,parents=True)
    lib = out/"cap.so"
    require(not lib.exists() and not (out/"cap_build.json").exists(), "fresh build required")
    shared = ["-fPIC","-shared"]
    with TemporaryDirectory(dir=out) as folder:
        root = Path(folder)
        overlay(root)
        generated = {k:digest(root/k) for k in ("cap_index.hpp","cap_index.cpp")}
        with tarfile.open(archive,"r:gz") as source:
            source.extractall(root,filter="data")
        stock = root/"hnswlib-0.8.0"
        run(["g++",*FLAGS,*shared,"-I",stock,"-I",ORIGINAL,
             root/"cap_index.cpp","-o",root/"cap.so"],check=True)

        # Keep both synthetic probes independent of the shipping AVX header.
        check = root/"crosscheck"
        copytree(stock/"hnswlib",check/"hnswlib")
        header = check/"hnswlib"/"space_ip.h"
        text = header.read_text()
        signature = KERNEL+"(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {"
        require(text.count(signature)==1,"unexpected kernel definition")
        header.write_text(text.replace(signature,signature+"\n    ++::kernel_calls;"))

        def probe(name):
            run(["g++",*FLAGS,"-I",check,"-I",ORIGINAL,root/(name+".cpp"),
                 "-o",root/name],check=True)
            return list(map(int,check_output([root/name],text=True).split()))

        adds,queries,writes,reads,repair,checked,resets = probe("cap_probe")
        require((adds,queries,resets)==(512,49,65537) and writes>repair>0 and reads>0 and
                checked>0, "independent kernel probe")
        tests,*values = probe("edge_probe")
        edge = dict(zip(EXTRA,values,strict=True))
        require(tests>=6 and 0<edge["changed"]<=edge["eligible_lists"]<=edge["base_evictions"]
                and 0<edge["max_id_checks"]<=7680, "bridge fixture")
        copyfile(root/"cap.so",lib)
    sources = {**PINS,**{k:digest(HERE/k) for k in ("edge_build.py","edge_store.hpp","edge_probe.cpp")}}
    info = dict(archive_sha256=SHA256,sha256=digest(lib),version="0.8.0",
                compiler=check_output(["g++","--version"],text=True).splitlines()[0],
                flags=FLAGS+shared,kernel=KERNEL,sources=sources,generated=generated,insertions=adds,
                queries=queries,insert_calls=writes,query_calls=reads,repair_calls=repair,
                edges_checked=checked,reset_queries=resets,edge_tests=tests,edge=edge)
    save(out/"cap_build.json",info)
    print(info,flush=True)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))

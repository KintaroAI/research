"""Synthetic CPU admission checks for bounded construction and stock controls."""
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import numpy as np

from .audit import load, require, save
from .cap_index import FIELDS, Index, budget, height, write_bound
from .graph_index import Index as Native, LIMIT, WIDTH
from .model import digest


def rejected(action):
    try:
        action()
    except (ValueError, FileExistsError):
        return
    raise ValueError("invalid operation accepted")


def census(trace, x, q):
    """Independently reconstruct every float32 score with the eight-lane AVX order."""
    if not trace:
        return 0
    levels, left, right, dist = zip(*trace)
    require(min(left)>=-1 and max(left)<len(x) and min(right)>=0 and max(right)<len(x),
            "label outside prefix")
    a = x[list(left)].copy()
    external = np.asarray(left)==-1
    if external.any():
        require(q is not None and external.all(), "external query")
        a[:] = q
    fields = (a*x[list(right)]).reshape(len(trace),-1,8)
    lanes = np.add.accumulate(fields,axis=1)[:,-1]
    scores = np.float32(1)-np.add.accumulate(lanes,axis=1)[:,-1]
    require(scores.tobytes()==np.asarray(dist,dtype=np.float32).tobytes(), "kernel precision")
    return len(trace)


def verify(answer, trace, n, write=False, stock=False):
    """Check result selection and every counter bound using the ordered trace."""
    stats = answer if write else answer[2]
    b = stats["budget"]
    require(tuple(stats)==FIELDS and len(trace)==stats["reads"]<=stats["bound"]
            and b<=budget(n) and stats["ns"]>0, "operation counts")
    pairs = {}
    upper, base, repairs = {}, {}, {}
    for l, left, right, d in trace:
        if write and left!=n-1:
            require(min(left,right)>=0 and max(left,right)<n-1 and left!=right, "repair labels")
            stage = repairs
        else:
            require(left==(n-1 if write else -1) and 0<=right<n-int(write), "search arguments")
            stage = upper if l else base
            if not l:
                require(right not in pairs, "duplicate at base")
                pairs[right]=d
        stage[l] = stage.get(l,0)+1
    require(stats["upper"]==sum(upper.values()) and stats["base"]==sum(base.values())
            and stats["repair"]==sum(repairs.values()) and max(upper.values(),default=0)<=64
            and max(repairs.values(),default=0)<=64 and stats["upper"]+stats["base"]<=b
            and stats["visit_resets"]==stats["visit_writes"]<=stats["visit_reads"]
            and stats["edge_reads"]<=32*stats["expansions"] and
            stats["expansions"]<=stats["upper"]+stats["base"], "stage work")
    if write:
        require(stats["bound"]<=write_bound(n) and stats["level"]<=height(n) and
                stats["offers"]<=16*(stats["level"]+1) and
                stats["cache_reads"]<=30*stats["offers"] and
                stats["evicted"]<=stats["accepted"]<=stats["offers"] and
                stats["edge_writes"]==stats["offers"]+stats["accepted"] and
                stats["chain_edges"]==2*int(n>1) and stats["bytes_written"]>=4*WIDTH,
                "insertion work")
    else:
        ids, distances, _ = answer
        want = sorted(pairs, key=lambda i:(pairs[i],i))[:4]
        require(ids==want and distances==[pairs[i] for i in want] and not repairs
                and not stats["edge_writes"] and not stats["bytes_written"], "bounded result")
        if not stock:
            require(len(ids)==min(n,b,4), "incomplete chain result")


def controls(out, stock_dir, folder, x, probes):
    path = folder/"stock.bin"
    raw = Native(stock_dir,len(x))
    for i, row in enumerate(x):
        raw.add(i,row)
        if i==63:
            # At precisely the last native call keep the native result,
            # including its tie order. One call earlier use the prefix.
            early = folder/"early.bin"
            raw.save(early)
            small = Index(out,len(x),path=early,stock=True)
            q = np.zeros(WIDTH,np.float32)
            ids, dist, count, _ = raw.search(q,32)
            require(0<count<budget(i+1), "small stock search")
            for limit in (count-1,count,budget(i+1)):
                full, cut = small.stock_probe(q,limit=limit,trace=True)
                require(full[:2]==(ids,dist) and full[2]["reads"]==count
                        and cut[2]["clipped"]==int(limit<count)
                        and len(small.trace)==min(limit,count), "native cutoff boundary")
                if limit>=count:
                    require(cut[:2]==(ids,dist), "changed native tie order")
                else:
                    want = sorted(set(j for _,_,j,_ in small.trace))[:4]
                    require(cut[:2]==(want,[1.]*len(want)), "clipped tie order")
            small.close()
    raw.save(path)
    index = Index(out,len(x),path=path,stock=True)
    require(index.size_bytes==path.stat().st_size and index.level==raw.level, "stock load")
    audit = index.audit(x)
    require(audit["edges"]>0 and audit["checked"]==0, "stock graph audit")
    rejected(lambda: index.add(len(x),x[0]))
    rejected(lambda: index.save(folder/"bad.bin"))
    checks, clipped, scores = 0, 0, 0
    for i, q in enumerate(probes):
        ids, dist, reads, _ = raw.search(q,32)
        for limit in (0, 1, 7, budget(len(x))):
            full, cut = index.stock_probe(q,limit=limit,trace=True)
            require(full[:2]==(ids,dist) and full[2]["reads"]==reads and
                    cut[2]==dict(reads=min(limit,reads),ns=0,clipped=int(reads>limit)) and
                    len(index.trace)==min(reads,limit), "native traversal drift")
            if reads>limit:
                best = sorted(set((d,j) for _,_,j,d in index.trace))[:4]
                require(cut[:2]==([j for _,j in best],[d for d,_ in best]), "prefix cutoff")
                clipped += 1
            else:
                require(cut[:2]==(ids,dist), "unclipped answer")
            scores += census(index.trace,x,q)
            checks += 1
        bounded = index.query(q,trace=True)
        verify(bounded,index.trace,len(x),stock=True)
        scores += census(index.trace,x,q)
    index.close()
    raw.close()
    return dict(native=checks, simulated_cutoffs=clipped, stock_boundary=3, stock_bounded=len(probes),
                stock_scores=scores)


def probes(out, stock_dir, folder):
    rng = np.random.default_rng(624)
    x = rng.normal(size=(512,WIDTH)).astype(np.float32)
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    questions = rng.normal(size=(20,WIDTH)).astype(np.float32)
    questions /= np.linalg.norm(questions,axis=1,keepdims=True)
    require(budget(LIMIT)==1010 and height(LIMIT)==4 and write_bound(LIMIT)==1330 and
            sum(write_bound(n) for n in range(1,LIMIT+1))==145403794, "budget arithmetic")
    rejected(lambda: Index(out,0))
    rejected(lambda: Index(out,LIMIT+1))
    tree = Index(out,len(x))
    require(tree.stats["allocated_bytes"]>len(x)*WIDTH*4 and tree.level==-1, "empty graph")
    verify(tree.query(x[0],trace=True),tree.trace,0)
    tree.save(folder/"empty.bin")
    empty = Index(out,len(x),path=folder/"empty.bin")
    require(empty.n==0 and empty.audit(x[:0])["edges"]==0, "empty snapshot")
    empty.close()
    rejected(lambda: tree.add(1,x[0]))
    rejected(lambda: tree.add(0,x[0,::-1]))
    rejected(lambda: tree.add(0,x[0].astype(float)))
    rejected(lambda: tree.add(0,np.full(WIDTH,np.nan,dtype=np.float32)))
    rejected(lambda: tree.add(0,x[0],limit=353))
    rejected(lambda: tree.stock_probe(x[0]))
    tiny = Index(out,4)
    for i in range(4):
        stats = tiny.add(i,x[0],limit=0,trace=True)
        verify(stats,tiny.trace,i+1,write=True)
    require(tiny.audit(np.repeat(x[:1],4,axis=0))["edges"]==0, "implicit chain alone")
    require(tiny.query(x[1])[0]==[0,1,2,3], "distance tie order")
    tiny.close()
    rejected(lambda: tiny.query(x[0]))

    # Save one prefix, then continue both copies. Compare every counter
    # except the duration and require identical serialized bytes.
    old = folder/"old.bin"
    scores, cut_checks, replaced, repair_stops, maximum = 0, 0, 0, 0, 0
    copy = None
    for i,row in enumerate(x):
        stats = tree.add(i,row,trace=True)
        verify(stats,tree.trace,i+1,write=True)
        if i<16 or i%13==0:
            scores += census(tree.trace,x[:i+1],None)
        replaced += stats["evicted"]
        repair_stops += stats["repair_stops"]
        maximum = max(maximum,stats["reads"])
        if copy is not None:
            other = copy.add(i,row,trace=True)
            require(all(other[k]==stats[k] for k in FIELDS if k!="ns") and
                    copy.trace==tree.trace, "continued insertion changed")
        if i+1 in (1,4,16,128,256,512):
            for limit in (0,1,2,3,4,5,11,63,64,65,100,budget(i+1)):
                q = questions[0]
                answer = tree.query(q,limit=limit,trace=True)
                verify(answer,tree.trace,i+1)
                scores += census(tree.trace,x[:i+1],q)
                cut_checks += 1
        if i+1==256:
            tree.save(old)
            old_hash = digest(old)
            copy = Index(out,len(x),path=old)
            require(copy.audit(x[:256])["reachable"]==256, "prefix reachability")
            rejected(lambda: Index(out,len(x),seed=625,path=old))
            rejected(lambda: Index(out,255,path=old))
    require(old_hash==digest(old) and replaced>0 and repair_stops>0, "prefix or saturated repair")
    rejected(lambda: tree.add(len(x),x[0]))
    rejected(lambda: tree.audit(x[::-1].copy()))
    first, second = folder/"one.bin", folder/"two.bin"
    tree.save(first)
    copy.save(second)
    rejected(lambda: tree.save(first))
    require(digest(first)==digest(second) and first.stat().st_size==tree.size_bytes, "reload")
    # Locate a real cached edge and corrupt one mantissa bit.
    data = bytearray(first.read_bytes())
    offset = 32
    while offset<len(data):
        offset += WIDTH*4
        level, = struct.unpack_from("<I",data,offset)
        offset += 4
        for _ in range(level+1):
            count, = struct.unpack_from("<I",data,offset)
            offset += 4
            if count:
                break
        if count: break
    require(offset<len(data), "no cache to corrupt")
    data[offset+4] ^= 1
    bad = folder/"corrupt.bin"
    bad.write_bytes(data)
    rejected(lambda: Index(out,len(x),path=bad))
    bad.write_bytes(data[:40])
    rejected(lambda: Index(out,len(x),path=bad))
    audit = tree.audit(x)
    require(audit["reachable"]==len(x) and audit["checked"]==tree.stats["edges"]
            and audit["chain_edges"]==2*(len(x)-1) and audit["max_base_degree"]==32
            and audit["max_upper_degree"]<=16, "reachable links")
    tree.close()
    copy.close()
    return dict(writes=len(x), prefixes=6, continued=256, snapshots=3, cut_checks=cut_checks,
                inspected_scores=scores, evicted=replaced, repair_stops=repair_stops,
                max_write=maximum, audit=audit, **controls(out,stock_dir,folder,x,questions))


def run(out, stock_dir):
    report = out/"cap_probe.json"
    require(not report.exists(), "fresh probe required")
    build = load(out/"cap_build.json")
    with TemporaryDirectory(dir=out) as folder:
        result = probes(out,stock_dir,Path(folder))
    result.update(sha256=build["sha256"],stock_sha256=digest(stock_dir/"graph.so"),
                  source_sha256=digest(Path(__file__)))
    save(report,result)
    print(result,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))

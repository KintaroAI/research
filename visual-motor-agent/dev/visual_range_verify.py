"""vm485. Assemble raw images independently by row, recount the selected pixels and audit controls."""
import json

import numpy as np

import boardvision_verify as board
import slow_vision_verify as check
import vision_drift_verify as old
import visual_range_audit as audit
from vision_drift import arguments,digest,require


def diagnostic(clips):
    count = len(clips)
    data = clips.reshape(count,-1).astype(np.int32)
    mean = data.sum(1)/16384
    contrast = np.sqrt((data*data).sum(1)/16384 - mean*mean)
    peak = (data==data.max(1)[:,None]).sum(1)/16384
    levels = np.array([len(set(frame.tolist())) for frame in data])
    steps = np.abs(clips[:,1:].astype(np.int32)-clips[:,:3]).sum((1,2,3))/(3*4096)
    rows = dict(mean=mean,sd=contrast,peak_fraction=peak,levels=levels,step=steps)
    return {k:[min(v),max(v)] for k,v in rows.items()},dict(
        unique=len(set(digest(np.ascontiguousarray(x)) for x in clips)),constant=int((levels==1).sum()))


def derive(out,data,report):
    with np.load(out/"observed.npz") as f:
        x = f["clips"]
        def total(key):
            return np.abs(x.astype(np.int16)-f[key]).sum((1,2,3))
        a,b = total("original"),total("standard")
    with np.load(data/"exp_00484/outcomes.npz") as f:
        raw = f["Chosen"]
    order = np.random.default_rng(48401).permutation(len(x))
    choice = b<a
    mix = np.zeros(len(x),bool)
    for i,index in enumerate(order):
        mix[index] = choice[order[i-1]]
    paths = dict(Original=np.zeros(len(x),bool),Standard=np.ones(len(x),bool),
                 Chosen=choice,Shuffled=mix,Labeled=np.arange(len(x))>=1920,Raw=raw)
    for world,mask in (("A",slice(896)),("Discs",slice(896,1920)),("Cursor",slice(1920,None))):
        spans,counts = diagnostic(x[mask])
        for field,limits in spans.items():
            np.testing.assert_allclose(report["cues"]["ranges"][field][world],limits,rtol=0,atol=1e-12)
        require(report["cues"]["counts"][world]==counts,"Repeated inputs")
        difference = sorted((a[mask]-b[mask]).tolist())
        n = len(difference)
        wanted = dict(n=n,original=sum(a[mask].tolist())/(16384*n),standard=sum(b[mask].tolist())/(16384*n),
                      min=difference[0]/16384,max=difference[-1]/16384,ties=difference.count(0),
                      median=(difference[n//2]+difference[n//2-1])/32768,nearest=min(map(abs,difference))/16384,
                      flips=int(np.count_nonzero(choice[mask]^raw[mask])))
        require(wanted==report["margins"][world],"Error distribution")
        for arm,path in paths.items():
            require(report["arms"][arm]["standard"][world]==path[mask].sum(),"Wrong pair counts")
    for v in report["cues"]["ranges"].values():
        separate = all(max(v[k][0],v["Cursor"][0])>min(v[k][1],v["Cursor"][1]) for k in ("A","Discs"))
        require(separate==v["separate"],"Wrong cue overlap")
    return paths


def verify(out,data):
    require(audit.audit(out,data)==json.loads((out/"precision.json").read_text()),"Precision mismatch")
    report = json.loads((out/"summary.json").read_text())
    rows = report["arms"]
    paths = derive(out,data,report)
    require(set(rows)==set(paths),"Arm set changed")
    prior = json.loads((data/"exp_00483/summary.json").read_text())["arms"]
    controls = json.loads((data/"exp_00484/summary.json").read_text())["arms"]
    for arm,ref in (("Original","Original"),("Standard","Standard"),("Raw","Chosen"),("Labeled","Labeled")):
        r,p = rows[arm],controls[ref]
        require(r["cursor"]==p["mixed_cursor"] and r["assessment"]==p["mixed_assessment"]
                and r["A"]==p["A"] and r["Discs"]==p["Discs"],"Raw metric parity")
    cursor = board.samples(data/"exp_00437")
    with np.load(data/"exp_00484/observed.npz") as f:
        left,right = f["original"][1920:],f["standard"][1920:]
    for arm,path in paths.items():
        actual = np.where(path[1920:,None,None,None],right,left)
        row = rows[arm]
        require(digest(actual)==row["pixel_sha256"]["Cursor"],"Cursor pixels")
        c = row["cursor"]
        board.check_scores(actual,cursor,c)
        require(row["sharp"]==(c["exact_clips"]>=1212 and c["edge_mae"]<=10 and c["command_correct"]>=606),
                "Sharpness")
        check.assessment(row,prior["Original"],prior["Both3000"])
    print("Verified all raw cursor outputs, group scores, precision, margins and cue diagnostics.",flush=True)
    parent = data/"exp_00483/pixels"
    with np.load(out/"outcomes.npz") as saved:
        for key,path in paths.items():
            np.testing.assert_array_equal(saved[key],path,strict=True)
        for world,(_,_,read) in check.inputs().items():
            region = slice(896) if world=="A" else slice(896,1920)
            with np.load(parent/f"{world}_Original.npz") as a,np.load(parent/f"{world}_Both3000.npz") as b:
                for kind in ("forecast","optical","still"):
                    source,other = a[kind],b[kind]
                    # Reuse a read only for byte-identical endpoint arrays in this probe.
                    cache = {}
                    for arm,path in paths.items():
                        frame = np.where(path[region,None,None],other,source)
                        sha = digest(frame)
                        require(sha==rows[arm]["pixel_sha256"][world+"_"+kind],"Changed raw endpoints")
                        if sha not in cache:
                            cache[sha] = read(frame)
                        hits = cache[sha]
                        if arm=="Original":
                            base = hits["hit"]
                        require(rows[arm][world][kind]==old.metrics(hits,base),"Endpoint metrics")
                        for key,signal in hits.items():
                            np.testing.assert_array_equal(saved[f"{world}_{arm}_{kind}_{key}"],signal,strict=True)
                    print(world,kind,"six controls and choices matched",len(cache),"distinct arrays",flush=True)
    precision = json.loads((out/"precision.json").read_text())
    valid = True
    for details in precision["candidates"].values():
        counts = details["all"]["counts"]
        tests = dict(pixel_maximum=not any(counts[4:]),pixel_fraction=sum(counts[2:])<=5151,
                     per_clip_score=details["peak_score_gap"]<=.05)
        require(tests==details["criteria"] and all(tests.values())==details["passed"],"Gate classification")
        valid = valid and all(tests.values())
    require(precision["passed"]==valid and report["precision"]==precision
            and report["diagnostic_only"]== (not valid),"Precision status")
    passes = valid and rows["Chosen"]["assessment"]["passed"]
    require(report["passes"]==passes and report["selective"]==(passes and not rows["Shuffled"]["assessment"]["passed"]),
            "Wrong conclusion")
    print("Verified all six arms from selected raw images.")
    if not valid:
        print("The transformed precision gate failed. Task scores remain diagnostic only.")


if __name__=="__main__":
    verify(*arguments())

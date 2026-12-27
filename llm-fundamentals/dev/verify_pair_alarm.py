"""Independent archive and vector-window review of F00080."""

from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from pair_alarm import arguments, Alarm


def check(test, what):
    if not test:
        raise ValueError(what)


def archive(folder, num, order, raw, provenance):
    key = str(num)+order
    references = {line.split()[1].lstrip("*"):line.split()[0]
                  for line in (folder/"SHA256SUMS").read_text().splitlines() if line.strip()}
    name = order+"-winner.npz"
    for filename, field in ((name,"scores"),("summary.json","summary")):
        computed = sha256((folder/filename).read_bytes()).hexdigest()
        check(computed==references[filename]==provenance[key][field], key+" source digest")
    header = json.loads((folder/"summary.json").read_bytes())
    model = header["arms"][order]["winner"]
    with np.load(folder/name,allow_pickle=False) as z:
        branches = np.stack([z["live"],z["saved"]])
        np.testing.assert_array_equal(raw[key],branches)
        check(np.isfinite(branches).all() and branches.min()>=0, key+" invalid loss")
        n = branches.shape[1]
        check(n==provenance[key]["length"], key+" length")
        winners = np.argmin(branches,axis=0)
        np.testing.assert_array_equal(winners,z["choice"])
        np.testing.assert_array_equal(winners,z["best"])
        if num in (64,67,72):
            lag = header["starts"][order]["alarm"]["step"]-6144
            check(n+lag==8192 and model["second"]["length"]==n-32*64,key+" alignment")
            check(num!=64 or lag==16,key+" F64 delay")
            np.testing.assert_array_equal(z["routed"],z["total"][-n:])
            for i,block in enumerate(model["visits"]):
                j=n-2048+64*i
                check(int(winners[j:j+64].sum()) == block["saved_updates"],key+" visits")
            check(len(model["visits"])==32 and model["returns"]["length"]==2048,key+" visits")
        else:
            check(model["end"]==n==(6144 if num==68 else 512), key+" continuation")
            check(header["source"]==provenance["64"+order]["summary"], key+" wrong parent")
            if num==74:
                check(header["plain"]==provenance["68"+order]["summary"], key+" wrong H reference")
    return branches[winners,np.arange(n)], header["data"].get("order")


def rolling(values, width):
    windows = np.lib.stride_tricks.sliding_window_view(values,width+4)
    past, recent = windows[:,:width], windows[:,width:]
    mean = past.mean(axis=1)
    sd = np.std(past,axis=1,ddof=0)
    cutoff = np.maximum(mean+.10,mean+3*sd)
    actual = recent.mean(axis=1)
    readings = np.column_stack([mean,sd,actual,cutoff,actual-cutoff])
    return np.pad(readings,((width+3,0),(0,0)),constant_values=np.nan)


def metrics(summary, values, width, offset, stop, readings):
    where = np.arange(max(width+3,offset),stop)
    cross = where[readings[where,4]>0]
    peak = where[readings[where,4].argmax()]
    check(summary["offset"]==offset and summary["n"]==stop-offset and summary["scored"]==len(where)
          and summary["crossings"]==len(cross), "Wrong coverage")
    for label,loc in (("first",int(cross[0]) if len(cross) else None),("peak",int(peak))):
        event = summary[label]
        if loc is None:
            check(event is None,"Unexpected alarm")
            continue
        check(event["row"]==loc-offset+1 and event["absolute"]==loc+1
              and event["remaining"]==stop-loc-1,"Wrong position")
        np.testing.assert_array_equal(event["recent"],values[loc-3:loc+1])
        np.testing.assert_allclose([event[k] for k in ("mean","sd","actual","limit","margin")],
                                   readings[loc],rtol=0,atol=1e-12)
    return len(where)


def path(raw, series, width, first, following=None):
    indices = [first]+([following] if following else [])
    values = np.concatenate([series[k] for k in indices])
    matrix = rolling(values, width)
    alarms = np.flatnonzero(matrix[:,4]>0)
    onset = int(alarms[0]+1) if len(alarms) else None

    # Compare the implementation with independent vector arithmetic for every eligible row.
    detector = Alarm(width)
    records = []
    for key in indices:
        for left,right in zip(*raw[key],strict=True):
            row = detector.observe(left,right)
            if row is not None:
                records.append(row)
    measured = matrix[width+3:]
    check(detector.first==onset, "First crossing differs")
    np.testing.assert_array_equal(measured[:,4]>0,np.asarray(records)[:,4]>0)
    delta = np.abs(measured-np.asarray(records)).max()
    check(delta<1e-12,"Window precision")
    return values,matrix,onset,delta


def verify(out,folders):
    names = ("summary.json","losses.json","comparison.html")
    data = [(out/name).read_bytes() for name in names]
    sums = "".join(f"{sha256(d).hexdigest()}  {name}\n" for d,name in zip(data,names,strict=True))
    check(sums==(out/"SHA256SUMS").read_text(),"Output checksum")
    html=Path(__file__).with_name("pair_alarm.html.in").read_text()
    check(html.count("__RESULTS__")==html.count("__LOSSES__")==1,"Missing page data")
    html=html.replace("__RESULTS__",data[0].decode().strip()).replace("__LOSSES__",data[1].decode().strip())
    check(html.encode()==data[2],"Viewer evidence")
    report,raw = map(json.loads,data[:2])
    clocks = report["clocks"]
    check(set(clocks)=={"128","512"},"Reference lengths")
    series = {}
    checked = 0
    error = 0.
    accepted = []
    for order in ("SG","GS"):
        continuation = []
        for n in (64,68,74):
            series[str(n)+order],key=archive(folders[n],n,order,raw,report["files"])
            if n in (68,74):
                continuation.append(key)
        check(continuation[0]==continuation[1] and continuation[0] is not None,"Different H permutations")
    for w in (128,512):
        g = clocks[str(w)]
        good = True
        check(set(g["main"])=={"SG","GS"},"Missing direction")
        for order,item in g["main"].items():
            source="64"+order
            idx=len(series[source])
            part=item["segments"]
            n,x,first,delta=path(raw,series,w,source)
            error=max(error,delta)
            checked+=metrics(part["opening"],n,w,0,idx-2048,x)
            checked+=metrics(part["returns"],n,w,idx-2048,idx,x)
            passed=first is None
            for label,key in (("H","68"+order),("X","74"+order)):
                vals,rows,alarm,delta=path(raw,series,w,source,key)
                error=max(error,delta)
                np.testing.assert_array_equal(rows[:idx],x)
                checked+=metrics(part[label],vals,w,idx,len(vals),rows)
                check(part[label]["latched"]==alarm,"Reset over seam")
                passed &= alarm is None if label=="H" else alarm in range(idx+1,idx+17)
            check(passed==item["passed"],"Direction gate")
            good &= passed
        check(good==g["primary"],"Main gate")
        if good:
            check(set(g["stress"])=={"67SG","67GS","72SG","72GS"},"Incomplete stress set")
            for key,c in g["stress"].items():
                num=int(key[:2])
                series[key],_=archive(folders[num],num,key[2:],raw,report["files"])
                vals,rows,alarm,delta=path(raw,series,w,key)
                error=max(error,delta)
                n=len(vals)
                checked+=metrics(c["segments"]["opening"],vals,w,0,n-2048,rows)
                checked+=metrics(c["segments"]["returns"],vals,w,n-2048,n,rows)
                check(c["passed"]==(alarm is None),"Stress gate")
                good &= alarm is None
        else:
            check(g["stress"] is None,"Unadmitted stress work")
        check(good==g["passed"],"Final verdict")
        if good:
            accepted.append(w)
    check(set(series)==set(raw)==set(report["files"]),"Extra or missing source")
    check(report["selected"]==min(accepted,default=None),"Clock choice")
    print(f"Verified {sum(map(len,series.values())):,} paired excerpts and {checked:,} distinct windows."
          f" Maximum absolute difference {error:.3g}. Selected {report['selected']}.")


if __name__=="__main__":
    _,out,paths = arguments()
    verify(out,paths)

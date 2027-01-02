"""F657 CPU replay of the eight saved paths, independent of the live selector.

Rebuild article trees and rescore every archive. For open histories use
the recorded dense scores and check the two endpoints against F625.
Count only comparisons on reachable nodes in each path's read budget.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

from .audit import load, log, require, save
from .model import digest, REV
from .routing import Merger

PATHS = tuple("".join(p) for p in product("JS",repeat=3))
CUTS = ((8,32),(4,16),(2,8))
NAMES = ("top","middle","visited")
READS = ("top_reads","middle_reads","bottom_reads","leaf_reads")
GROUPS = ("top_groups","middle_groups","bottom_groups")
SCORES = {"fine":1,**{a+str(w):w for a in "JS" for w,_ in CUTS}}
COUNT = (3243,3278,1918)
WORK = "df9478b01097f0df9d178f2a52b753dd4d5f679e30461aeb8258c5b8b4d13f16"
PINS = {
    "audit.json":"09ec1c354e0076555afb8e8bd645de0e28eaae72dab7af5f2e96c79a34a0d4b7",
    "training.json":"5dbce5a354455c293b83203043f4ffdb302fe171c247251122c8f47b8f7f1cc8",
    "transfer.npz":"9b83e4eaa0fe4efe32e04d3356c57a23dac403c1f57d3528df3690982e68c145",
    "transfer.json":"a6df066da0b433c96861903834521e421f6e2ee0c3d584f05f07db8c9e4a7431",
    "J.pt":"244fa58bab0d1d018c3f7ebd90f3fc8fbee43b8478bddbe9971485271d441e7e",
    "S.pt":"cf000507cd368cfd88fa920ca24425e8a8cb73dd2cbc348bbdb064ea14a52d54",
}
PUBLIC = "dd2c284aef7a7797413749dbfe50330d7d09f62f823ca396c7901d7369e942a9"
OPEN = "afca755a690472077a773b9648a21567cf6c3eff0bd82fe462e1e523367bf04b"
SOURCE = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
CACHE = {
    "index.json":"80c3c7d730b1f2da81c4213c40e50e61e8d68b8b4b0dda8b4b48e49959966a00",
    "tokens.npy":"b6c3607c9c196e9dfec268dcb27117aacc23ebed2c3aab6693049e37a157c1fc",
    "vectors.npy":"1517677fc3a99aacedacf0f4b40b9a1f8f811013a66a75a33bfdda20512268e4",
}


def hashes(work,latent,out):
    raw = ["articles_gate.json","open_gate.json","qualification.json",
           "open_meta.json","open.jsonl","open_tables.npz"]
    for i in range(3):
        raw.extend((f"archive{i}.npz",f"walk_archive{i}.npz"))
    files = {}
    for prefix,root,items in (("work",work,("manifest.json","test.npz","test.jsonl")),
                              ("latent",latent,(*PINS,"open/public.jsonl","open.json")),("out",out,raw)):
        files.update({prefix+"/"+f:digest(root/f) for f in items})
    return files


def manifests(work,latent,out,files):
    require(files["work/manifest.json"]==WORK and files["latent/open/public.jsonl"]==PUBLIC
            and files["latent/open.json"]==OPEN and
            all(files["latent/"+k]==h for k,h in PINS.items()),"source pins")
    original = load(work/"manifest.json")
    prior = load(latent/"transfer.json")
    require(original["revision"]==REV and original["seed"]==619 and
            files["work/test.npz"]==original["files"]["test.npz"]==prior["replay"]["test_sha256"]
            and files["work/test.jsonl"]==original["provenance"]["test.jsonl"] and
            prior["replay"]["transfer_sha256"]==PINS["transfer.npz"],"article files")
    articles = np.random.default_rng(619).permutation(442).tolist()
    require(original["articles"]==dict(train=articles[:354],dev=articles[354:398],test=articles[398:]),
            "article split")
    gate = load(out/"articles_gate.json")
    banks = {k:files["out/"+k] for k in ("archive0.npz","archive1.npz","archive2.npz")}
    qualified = dict(banks,**{k:files["out/"+k] for k in ("articles_gate.json","open_gate.json")})
    require(gate["files"]==banks and gate["counts"]==list(COUNT) and gate["pins"]==PINS
            and gate["articles"]==44 and gate["flat"]==prior["flat_all"]==8154
            and gate["endpoints"]==dict(J=7948,S=7913)
            and load(out/"qualification.json")["files"]==qualified,"admitted article inputs")
    return prior,articles[398:]


def grouping(keys):
    """F444 stable median splits. Resolve equal projection values in prior order."""
    values = keys.astype(np.float64)

    def split(ids):
        if len(ids)<=1:
            return ids
        data = values[ids]
        def farthest(center):
            d = data-center
            return data[np.argmax(np.einsum("ij,ij->i",d,d))]
        a = farthest(data.mean(0))
        score = np.einsum("ij,j->i",data,a-farthest(a))
        left = np.zeros(len(ids),bool)
        left[np.argsort(score,kind="stable")[:len(ids)//2]] = True
        return np.concatenate((split(ids[left]),split(ids[~left])))
    return split(np.arange(len(keys)))


def priority(values,order):
    """Sort every address by the tie key, then stably sort by decreasing score."""
    first = np.argsort(order)
    return first[np.argsort(-values[:,first],axis=1,kind="stable")]


def visible(ranking,parents,n):
    """Mask a complete level using the previous winners. Never sort only the winners."""
    if parents is None:
        require(ranking.shape[1]==n,"root coverage")
        return ranking
    allowed = np.zeros((len(ranking),ranking.shape[1]//2),bool)
    np.put_along_axis(allowed,parents,True,axis=1)
    take = np.take_along_axis(allowed,ranking//2,axis=1)
    require((take.sum(1)==n).all(),"visible archive nodes")
    return ranking[take].reshape(len(ranking),n)


def ranks(cues,keys,bank,models):
    """Rebuild two separate trees and compare the complete scores one cue at a time."""
    order = bank["order"]
    layers = {"fine":keys}
    with torch.inference_mode():
        for arm,model in models.items():
            x = torch.from_numpy(keys)
            for width in (2,4,8):
                x = model(x)
                layers[arm+str(width)] = x.numpy()
    require(set(bank)==set(SCORES)|{"ids","order"},"score fields")
    result = {}
    for key,w in SCORES.items():
        matrix = layers[key]
        old = bank[key]
        require(matrix.dtype==np.float32 and matrix.shape==(1024//w,768)
                and np.all(np.abs(np.linalg.norm(matrix,axis=1)-1)<1.e-5)
                and old.shape==(len(cues),len(matrix)) and old.dtype==np.float64 and
                np.isfinite(old).all(),(key,"score layout"))
        for cue,record in zip(cues,old,strict=True):
            now = np.einsum("ij,j->i",matrix,cue,dtype=np.float64)
            require(np.array_equal(now,record),(key,"dense article score"))
        result[key] = priority(old,order.reshape(-1,w).min(1))
    return result


def covers(selected,labels,width):
    return (selected==labels[:,None]//width).any(1)


def article_paths(sorted_ids,ids,gold,walk,ref,rows,totals):
    require(set(walk)=={p+str(k) for p in PATHS for k in range(4)},"saved path fields")
    flat = sorted_ids["fine"][:,:4]
    require(np.array_equal(ids[flat],ref["flat"][rows]),"F625 flat order")
    peak = flat[:,0]
    for arm in "JS":
        # F625's direct masks are stored bottom-up, including best-flat-leaf survival.
        for w,keep in CUTS:
            table = sorted_ids[arm+str(w)]
            col = (2,4,8).index(w)
            for tag,k in (("direct",keep),("direct16",16//w)):
                for suffix,y in (("",gold),("_best",peak)):
                    name = arm+"_"+tag+suffix
                    require(np.array_equal(covers(table[:,:k],y,w),ref[name][rows,col]),
                            (name,w,"independent depth"))
    shared = {}
    for path in PATHS:
        parent = None
        cost = 0
        flags = []
        for j,(w,keep) in enumerate((*CUTS,(1,4))):
            key = "fine" if w==1 else path[j]+str(w)
            candidates = visible(sorted_ids[key],parent,(128,64,32,16)[j])
            cost += candidates.shape[1]
            parent = candidates[:,:keep]
            actual = walk[path+str(j)]
            expected = ids[parent] if w==1 else parent
            require(actual.dtype==np.int64 and np.array_equal(actual,expected),
                    (path,j,"ordered winners or ancestry"))
            flags.append(covers(parent,gold,w))
            if w>1:
                prefix = path[:j+1]
                require(np.array_equal(shared.setdefault(prefix,actual),actual),(path,j,"earlier cut"))
                if path[0]*3==path:
                    for tag,y in (("route",gold),("route_best",peak)):
                        require(np.array_equal(covers(parent,y,w),ref[path[0]+"_"+tag][rows,j]),
                                (path,j,tag))
        if path[0]*3==path:
            require(np.array_equal(walk[path+"0"],ref[path[0]+"_top"][rows]) and
                    np.array_equal(walk[path+"3"],ref[path[0]+"_ranking"][rows]),
                    (path,"F625 endpoints"))
        hit = np.array(flags)
        require(not np.any(hit[1:]&~hit[:-1]) and cost==240,"lost source reappeared or route work")
        totals[path] += np.r_[hit.sum(1),cost*len(rows)]
    return int(covers(flat,gold,1).sum())


def result(row):
    a,b,c,hits,reads = map(int,row)
    require(a>=b>=c>=hits>=0 and reads>0,"invalid outcome or cost")
    return dict(survived=[a,b,c],hits=hits,reads=reads)


def articles(work,latent,out,prior,held):
    with np.load(work/"test.npz",allow_pickle=False) as f:
        x,q,pos,owner = (f[k] for k in ("x","q","pos","article"))
    require(x.shape==(2654,768) and q.shape==(sum(COUNT),768) and x.dtype==q.dtype==np.float32 and
            pos.shape==(len(q),) and owner.shape==(len(x),) and set(owner)==set(held) and
            np.array_equal(np.unique(pos),np.arange(len(x))),"test labels")
    for r,y in zip(log(work/"test.jsonl"),pos,strict=True):
        require(r["pos"]==y and r["article"]==owner[y],"source assignment")
    training = load(latent/"training.json")
    models = {}
    for a in "JS":
        require(training["arms"][a]["sha256"]==PINS[a+".pt"],(a,"weights"))
        model = Merger("C")
        model.load_state_dict(torch.load(latent/(a+".pt"),map_location="cpu",weights_only=True))
        models[a] = model.eval().requires_grad_(False)
    with np.load(latent/"transfer.npz",allow_pickle=False) as f:
        ref = {k:f[k] for k in f.files if k=="flat" or k.startswith(("J_","S_"))}
    shuffle = np.random.default_rng(621).permutation(len(x))
    location = np.argsort(shuffle)[pos]
    totals = {path:np.zeros(5,np.int64) for path in PATHS}
    flat = 0
    for i,raw in enumerate(np.resize(shuffle,(3,1024))):
        rows = np.flatnonzero(location//1024==i)
        require(len(rows)==COUNT[i] and len(np.unique(raw))==1024,"archive coverage")
        order = grouping(x[raw])
        ids = raw[order]
        gold = np.argsort(order)[location[rows]%1024]
        with np.load(out/f"archive{i}.npz",allow_pickle=False) as f:
            bank = dict(f)
        require(np.array_equal(order,bank["order"]) and np.array_equal(ids,bank["ids"]) and
                np.array_equal(ids[gold],pos[rows]),(i,"archive permutation or target"))
        sorted_ids = ranks(q[rows],x[ids],bank,models)
        with np.load(out/f"walk_archive{i}.npz",allow_pickle=False) as f:
            flat += article_paths(sorted_ids,ids,gold,dict(f),ref,rows,totals)
        del bank,sorted_ids
    require(flat==8154,"F625 flat hits")
    checked = {key:result(value) for key,value in totals.items()}
    for a in "JS":
        r = checked[a*3]
        require(r["hits"]==prior["arms"][a]["complete"] and
                r["survived"]==prior["arms"][a]["route"],(a,"F625 totals"))
    return checked


def history_paths(order,counts,tables):
    """Generate only children of surviving groups. Keep identities in raw window order."""
    n = len(order)
    require(all(type(v) is int and v>0 for v in counts) and sum(counts)==n>0 and
            all(type(i) is int for i in order) and sorted(order)==list(range(n)),
            "window order or session membership")
    owners = [i for i,size in enumerate(counts,1) for _ in range(size)]
    scores = dict(zip(order,tables["fine"].tolist(),strict=True))
    peaks = {}
    for i,v in scores.items():
        peaks[owners[i]] = max(v,peaks.get(owners[i],-np.inf))
    for name,w in SCORES.items():
        values = tables[name]
        require(len(values)==(n+w-1)//w and (n%w!=1 or values[-1]==scores[order[-1]]),
                (name,"partial group or singleton changed"))
    shared,answers = {},{}
    for path in PATHS:
        trace = dict(n_windows=n)
        eligible = range((n+7)//8)
        previous = set(range(n))
        for j,(w,k) in enumerate(CUTS):
            values = tables[path[j]+str(w)]
            def priority(i):
                return -values[i],min(order[w*i:w*(i+1)])
            chosen = sorted(sorted(eligible,key=priority)[:k])
            prefix = path[:j+1]
            require(chosen==shared.setdefault(prefix,chosen),(path,j,"earlier choice changed"))
            trace[GROUPS[j]],trace[READS[j]] = chosen,len(eligible)
            members = {i for g in chosen for i in order[w*g:w*(g+1)]}
            require(members<=previous and len(members)<=w*k and
                    (n>w*k or len(members)==n),(path,j,"window visibility"))
            trace[NAMES[j]] = sorted({owners[i] for i in members})
            trace["full_"+NAMES[j]] = sorted({owners[i] for i in members
                                               if scores[i]==peaks[owners[i]]})
            previous = members
            eligible = [c for g in chosen for c in (2*g,2*g+1) if c*(w//2)<n]
        require({order[i] for i in eligible}==members,(path,"leaf visibility"))
        trace.update(windows=sorted(members),leaf_reads=len(members))
        raw = sorted(members,key=lambda i:(-scores[i],i))
        ranking = list(dict.fromkeys(owners[i] for i in raw))[:4]
        answers[path] = dict(ranking=ranking,trace=trace,candidates=len(raw),
                             reads=sum(trace[k] for k in READS))
    return answers,owners


def endpoints(row,old,tables,answers,owners):
    case,order = row["case"],row["order"]
    gold = set(row["common"]["support"])
    for arm in "JS":
        item,ref = answers[arm*3],old["arms"][arm]
        hits = gold.intersection(item["ranking"])
        require(all(item[k]==ref[k] for k in ("ranking","reads","candidates")) and
                all(ref["trace"][k]==v for k,v in item["trace"].items()
                    if k not in GROUPS[1:]),(case,arm,"F625 endpoint"))
        if gold:
            require((ref["scores"]["all"],ref["scores"]["any"])==(hits==gold,bool(hits)),
                    (case,arm,"F625 scores"))
        else:
            require("all" not in ref["scores"] and "any" not in ref["scores"],
                    (case,arm,"no support denominator"))
        if len(order)%8==1:
            i = order[-1]
            margins = [float(v[-1]-max(v[:-1])) for v in
                       (tables[arm+str(w)] for w in (2,4,8))]
            opened = [(len(order)-1)//w in item["trace"][k]
                      for (w,_),k in zip(CUTS,GROUPS,strict=True)]
            require(ref["trace"]["singleton"]==dict(window=i,address=owners[i],margins=margins,
                    relevant=owners[i] in gold,opened=opened),(case,arm,"singleton"))
        else:
            require("singleton" not in ref["trace"],(case,arm,"spurious singleton"))


def open_inputs(out,files):
    gate,meta = (load(out/name) for name in ("open_gate.json","open_meta.json"))
    pins = {k:PINS[k] for k in ("J.pt","S.pt","audit.json","training.json")}
    pins.update({"open/public.jsonl":PUBLIC,"open.json":OPEN})
    states = gate["states"]
    require(gate["pins"]==pins and gate["source_sha256"]==SOURCE and gate["cache"]==CACHE and
            len(set(states))==len(states)==500 and
            all(len(v)==64 and len(bytes.fromhex(v))==32 for v in states) and
            sha256("".join(states).encode()).hexdigest()==gate["states_sha256"]==meta["states_sha256"],
            "open preflight or model inputs")
    raw = ("open_gate.json","open.jsonl","open_tables.npz")
    require(meta["files"]=={k:files["out/"+k] for k in raw} and
            tuple(meta["conditions"])==PATHS,"open output identity")
    with np.load(out/"open_tables.npz",allow_pickle=False) as f:
        arrays = dict(f)
    require(set(arrays)==set(SCORES) and all(v.ndim==1 and v.dtype==np.float64 and
            np.isfinite(v).all() and abs(v).max()<1.0001 for v in arrays.values()),"open scores")
    return gate,meta,arrays


def histories(latent,out,files):
    gate,meta,arrays = open_inputs(out,files)
    prior = load(latent/"open.json")["primary"]["arms"]
    total = {a:np.zeros(5,np.int64) for a in PATHS}
    work = {a:Counter() for a in PATHS}
    seen,offset,counts,other = set(),Counter(),Counter(),Counter()
    old = (r for r in log(latent/"open/public.jsonl") if r["dataset"]=="longmemeval")
    for row,ref in zip(log(out/"open.jsonl"),old,strict=True):
        case,q,n = row["case"],row["common"],row["n_windows"]
        gold = set(q["support"])
        size = len(gold)
        require(case not in seen and all(row[k]==ref[k] for k in
                ("dataset","case","index","scale","common")) and row["index"]==1 and
                row["scale"]=="mixed" and len(row["counts"])==q["at"] and
                q["support"]==sorted(gold) and all(1<=i<=q["at"] for i in gold) and
                q["over_budget"]==(size>4) and (size==0)==(q["group"]=="abstention")
                and n==len(row["order"]),(case,"identity, coverage or support"))
        seen.add(case)
        local = {}
        for k,w in SCORES.items():
            start = offset[k]
            offset[k] += (n+w-1)//w
            local[k] = arrays[k][start:offset[k]]
        answers,owners = history_paths(row["order"],row["counts"],local)
        require(row["arms"]==answers,(case,"open path, visibility, work or ranking"))
        endpoints(row,ref,local,answers,owners)
        counts.update(histories=1,eligible=int(size>0),missing=int(not size),over_budget=int(size>4),
                      single=int(size==1),multi=int(size>1),singletons=int(n%8==1),checks=2)
        for path,item in answers.items():
            trace = item["trace"]
            work[path].update(reads=item["reads"],candidates=item["candidates"],
                              **{k:trace[k] for k in READS})
            total[path][-1] += item["reads"]
            if gold:
                flags = [gold.issubset(trace[k]) for k in NAMES]+[gold.issubset(item["ranking"])]
                require(flags==sorted(flags,reverse=True) and not (size>4 and flags[-1]),
                        (case,path,"inconsistent survival"))
                total[path][:4] += flags
                other[path] += int(bool(gold.intersection(item["ranking"])))
    expected = dict(histories=500,eligible=470,missing=30,single=170,multi=300,over_budget=14,
                    singletons=64,checks=1000)
    require(dict(counts)==expected and all(gate[k]==v for k,v in expected.items()) and
            offset=={k:len(x) for k,x in arrays.items()} and work==meta["arms"],
            "history, score or work coverage")
    windows = offset["fine"]
    groups = sum(offset["J"+str(w)] for w,_ in CUTS)
    storage = dict(windows=windows,leaf_bytes=3072*windows,J_bytes=3072*groups,S_bytes=3072*groups,
                   index_bytes=8*(2*windows+groups),offline_scores=windows+2*groups,
                   offline_bytes=8*(windows+2*groups),
                   archive_bytes=sum((out/k).stat().st_size for k in meta["files"]))
    require(meta["storage"]==storage,"open summary, index or offline table bytes")
    checked = {path:result(v) for path,v in total.items()}
    for arm in "JS":
        path = arm*3
        r = checked[path]
        totals = dict(work[path],all=r["hits"],any=other[path])
        require(gate["arms"][arm]==dict(totals,matched=500) and
                all(prior[arm][k]==v for k,v in totals.items()) and
                r["survived"]==[prior[arm]["survival"][k] for k in NAMES],(arm,"F625 open totals"))
    return checked,storage["offline_scores"]


def run(work,latent,out):
    torch.set_num_threads(1)
    files = hashes(work,latent,out)
    prior,held = manifests(work,latent,out,files)
    article = articles(work,latent,out,prior,held)
    history,scores = histories(latent,out,files)
    require(hashes(work,latent,out)==files,"changed validation inputs")
    offline = dict(articles=sum(COUNT)*sum(1024//w for w in SCORES.values()),open=scores)
    save(out/"validated.json",dict(files=files,articles=article,open=history,offline_scores=offline))
    print("All eight paths reproduced. Dense diagnostic scores",offline,flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))

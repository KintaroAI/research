"""F621 held-out article retrieval. Full-level diagnostics are outside the live cost.

Use the F619 scoring path on the five matched trees. Reconstruct the archived
coordinates and replay each question independently before publishing counts.
"""
import os
from pathlib import Path
import sys

import numpy as np

from .audit import load, require, save
from .geometry import PIN
from .model import digest
from .route_learn import dataset, partition, SIZE
from .route_transfer import best, consider, delta
from .routing import SEED
from .verify_route import build
from .verify_transfer import descend, MASKS


READS = [128, 64, 32, 16]
REFERENCES = ("A", "C")


def trace(models, x, q, pos):
    """Score each question once in its archive, preserving the original tie order."""
    archives = partition(x, pos, np.random.default_rng(SEED+2))
    original = np.random.default_rng(SEED+2).permutation(len(x))
    data = {"flat":np.full((len(q),4), -1, dtype=np.int64)}
    for i, group in enumerate(archives):
        ids = np.take(original, np.arange(i*SIZE, (i+1)*SIZE), mode="wrap")
        inverse = np.full(len(x), -1)
        inverse[ids] = np.arange(SIZE)
        order = inverse[group.ids]
        require(np.array_equal(np.sort(order),np.arange(SIZE)), "archive order")
        ordered = x[group.ids]
        stacks = {a:f(ordered) for a,f in models.items()}
        require(np.array_equal(ordered,x[group.ids]), "mutated inputs")
        for depth, source in enumerate(("C","C","A")):
            require(np.array_equal(stacks["H"][depth],stacks[source][depth]),
                    (i,depth,"hybrid matrix"))
        priority = order.reshape(-1,8).min(1)
        for start in range(0,len(group.rows),256):
            rows = group.rows[start:start+256]
            gold = group.pos[start:start+256]
            queries = q[rows]
            fine = np.einsum("ik,jk->ij",queries,ordered,dtype=np.float64)
            flat = best(fine,order,4)
            data["flat"][rows] = group.ids[flat]
            for a, stack in stacks.items():
                batch = consider(stack,1,queries,gold,flat[:,0],order,fine)
                batch["ranking"] = group.ids[batch["ranking"]]
                # Keep the exact ordered branch list, not just its target coverage.
                dots = np.einsum("ik,jk->ij",queries,stack[2],dtype=np.float64)
                batch["top"] = best(dots,priority,32).astype(np.uint8)
                for suffix,value in batch.items():
                    name = a+"_"+suffix
                    if name not in data:
                        data[name] = np.empty((len(q),value.shape[1]),dtype=value.dtype)
                    data[name][rows] = value
        print("Scored archive",i+1,len(group.rows),"questions",flush=True)
    require((data["flat"]>=0).all(), "missing flat result")
    return data


def parity(data, reference):
    """Require exact F619 rankings, direct and conditional masks on both controls."""
    names = ["flat"] + [a+"_"+f for a in REFERENCES for f in (*MASKS,"ranking")]
    with np.load(reference/"transfer.npz") as old:
        for name in names:
            require(np.array_equal(data[name],old[name]), ("reference parity",name))
    require(np.array_equal(data["H_top"],data["A_top"]), "hybrid top choices")
    for suffix in ("direct16","direct16_best","direct","direct_best"):
        expected = np.column_stack((data["C_"+suffix][:,:2], data["A_"+suffix][:,2]))
        require(np.array_equal(data["H_"+suffix],expected), ("hybrid",suffix))
    return len(names)


def replay(models, x, q, pos, data):
    """Independent per-question sort in archive coordinates, including actual ties."""
    shuffled = np.random.default_rng(621).permutation(len(x))
    locations = np.argsort(shuffled)[pos]
    groups = np.resize(shuffled, ((len(x)+SIZE-1)//SIZE,SIZE))
    # F619's replay builds A directly from the leaves. Rebuild H independently.
    learned = {a:f for a,f in models.items() if a not in ("A","H")}
    ties = {a:np.zeros(3,dtype=int) for a in models}
    leaf_ties, counts = 0,[]
    for i,ids in enumerate(groups):
        rows = np.flatnonzero(locations//SIZE==i)
        require(len(np.unique(ids))==SIZE and len(rows)>0, ("membership",i))
        counts.append(len(rows))
        keys,_,order,stack = build(x,[(int(j),int(j)+1) for j in ids],learned)
        stack["H"] = [*stack["C"][:2],stack["A"][2]]
        order = np.asarray(order)
        priority = order.reshape(-1,8).min(1)
        for row in rows:
            gold = locations[row]%SIZE
            require(ids[gold]==pos[row], (row,"target"))
            cue = q[row]
            scores = np.einsum("ij,j->i",keys,cue,dtype=np.float64)
            flat = np.argsort(-scores,kind="stable")
            leaf_ties += int(np.any(np.diff(scores[flat])==0))
            require(np.array_equal(data["flat"][row],ids[flat[:4]]), (row,"flat"))
            for a,tree in stack.items():
                masks, ranked, tied = descend(order,tree,cue,1,gold,flat)
                ties[a] += tied
                dots = np.einsum("ij,j->i",tree[2],cue,dtype=np.float64)
                chosen = np.lexsort((priority,-dots))[:32]
                require(np.array_equal(chosen,data[a+"_top"][row]), (row,a,"top"))
                require(np.array_equal(ids[ranked],data[a+"_ranking"][row]), (row,a,"ranking"))
                for field, mask in zip(MASKS,masks,strict=True):
                    require(np.array_equal(mask,data[a+"_"+field][row]), (row,a,field))
        print("Replayed archive",i+1,len(rows),"questions",flush=True)
    require(sum(counts)==len(q), "replay coverage")
    return dict(questions_per_archive=counts,rows_with_leaf_ties=leaf_ties,
                rows_with_node_ties_top_down={a:v.tolist() for a,v in ties.items()},
                rankings=len(q)*len(models),hybrid_top_checks=len(q),
                comparisons_per_route=READS,comparisons=sum(READS))


def loss_stage(success, other, route):
    """First missed selection for outcomes won by success and lost by other."""
    subset = success & ~other
    remaining = route[subset].sum(0)
    losses = -np.diff([subset.sum(),*remaining,0])
    require((losses>=0).all() and losses.sum()==subset.sum(), "bad loss partition")
    return losses.tolist()


def summary(arms, data, pos, labels, windows, archives):
    flat = data["flat"]
    wins = {a:(data[a+"_ranking"]==pos[:,None]).any(1) for a in arms}
    peak = {a:(data[a+"_ranking"][:,0]==flat[:,0]) for a in arms}
    flat_hits = (flat==pos[:,None]).any(1)
    report = dict(questions=len(pos),articles=len(np.unique(labels)),windows=windows,
                  archives=archives,archive_size=SIZE,comparisons_per_route=READS,
                  comparisons=sum(READS),flat_all=int(flat_hits.sum()),
                  flat_first=int((flat[:,0]==pos).sum()),arms={})
    for a in arms:
        rank = data[a+"_ranking"]
        result = {field:data[a+"_"+field].sum(0).tolist() for field in MASKS}
        result.update(complete=int(wins[a].sum()),first=int((rank[:,0]==pos).sum()),
                      peak=int(peak[a].sum()),retained_flat=int((wins[a] & flat_hits).sum()))
        for ref in REFERENCES:
            pair = delta(wins[a],wins[ref],labels)
            pair["lost_at"] = loss_stage(wins[ref],wins[a],data[a+"_route"])
            pair["gained_at"] = loss_stage(wins[a],wins[ref],data[ref+"_route"])
            pair["peak"] = delta(peak[a],peak[ref],labels)
            pair["direct16"] = [delta(data[a+"_direct16"][:,j],data[ref+"_direct16"][:,j],
                                      labels) for j in range(3)]
            result["vs_"+ref] = pair
        report["arms"][a] = result
    return report


def verify_pairs(report, data, pos, labels):
    """Cross-check paired counts and article bootstrap by resampling article weights."""
    ids = sorted(set(labels))
    samples = np.random.default_rng(619).choice(len(ids),size=(20000,len(ids)))
    weights = np.zeros((len(samples),len(ids)),dtype=np.int64)
    np.add.at(weights,(np.arange(len(samples))[:,None],samples),1)
    indices = [np.flatnonzero(labels==i) for i in ids]
    sizes = weights @ np.asarray(list(map(len,indices)))
    outcomes = {}
    for a,r in report["arms"].items():
        ranks = data[a+"_ranking"]
        correct = np.array([goal in row for row,goal in zip(ranks,pos,strict=True)])
        best_hit = data[a+"_route_best"][:,-1]
        require(correct.sum()==r["complete"] and best_hit.sum()==r["peak"] and
                np.array_equal(best_hit,ranks[:,0]==data["flat"][:,0]), (a,"hits"))
        outcomes[a] = (correct,best_hit,*data[a+"_direct16"].T)
    for a,r in report["arms"].items():
        for ref in REFERENCES:
            pair = r["vs_"+ref]
            for candidate,old,result in zip(outcomes[a],outcomes[ref],
                                            (pair,pair["peak"],*pair["direct16"]),strict=True):
                counts = np.bincount(old.astype(int)*2+candidate,minlength=4)
                _,gained,lost,kept = counts
                require((gained,lost,kept,gained-lost)==tuple(result[k] for k in
                        ("gained","lost","kept","net")), (a,ref,"paired counts"))
                changes = np.asarray([candidate[ix].sum()-old[ix].sum() for ix in indices])
                draws = weights @ changes
                interval = np.percentile(draws/sizes*100,[2.5,97.5])
                require(np.allclose(interval,result["ci95_pp"],atol=1e-10,rtol=0),
                        (a,ref,"paired interval"))


def run(work,out):
    from .repair import ARMS, builders
    previous = Path(os.environ["ROUTE_MODELS"])
    require(out.resolve()==Path(os.environ["REPAIR_MODELS"]).resolve(), "candidate directory")
    for filename in ("transfer.npz","training.json"):
        require(digest(previous/filename)==PIN[filename], ("F619 artifact",filename))
    require(load(previous/"training.json")["manifest"]==digest(work/"manifest.json"),
            "F619 split")
    x,q,pos = dataset(work,"test")
    with np.load(work/"test.npz") as z:
        articles = z["article"]
    require((len(x),len(q))==(2654,8439) and
            set(articles[pos])==set(np.random.default_rng(619).permutation(442)[398:]),
            "article coverage")
    models = builders()
    require(set(models)==set(ARMS)=={"A","C","H","L","M"}, "unexpected arms")
    path = out/"transfer.npz"
    require(not path.exists(), "fresh destination required")
    arrays = trace(models,x,q,pos)
    np.savez(path,**arrays)
    with np.load(path) as z:
        saved = {k:z[k] for k in z.files}
    control_count = parity(saved,previous)
    checked = replay(models,x,q,pos,saved)
    require(checked["questions_per_archive"]==[3243,3278,1918], "SQuAD groups")
    report = summary(ARMS,saved,pos,articles[pos],len(x),3)
    verify_pairs(report,saved,pos,articles[pos])
    save(out/"transfer.json",report)
    checked.update(reference_arrays=control_count,transfer_sha256=digest(path),
                   summary_sha256=digest(out/"transfer.json"),test_sha256=digest(work/"test.npz"))
    save(out/"transfer_check.json",checked)
    for a,v in report["arms"].items():
        print(a,v["direct16"],v["route"],v["complete"],"vs A",v["vs_A"]["net"],
              "vs C",v["vs_C"]["net"],flush=True)


if __name__=="__main__":
    if len(sys.argv)!=3:
        sys.exit("usage: python -m e5_memory.trial_transfer WORK OUT")
    run(*map(Path,sys.argv[1:]))

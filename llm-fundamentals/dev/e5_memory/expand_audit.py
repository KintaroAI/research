"""F645. Independent CPU replay from public paragraphs and pinned F612 windows."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

import numpy as np

from . import links_audit as base
from .audit import load, require, save
from .campaign import verify

PIN = "0a854ef73834253e4e6f48302aedaaddbd57b5cb2d293077d5499ad94dad36b5"
ARMS = ("Link", "Follow", "Parallel", "FollowShift", "FollowRank", "ParallelShift", "ParallelRank")
POLICIES = ("Follow", "Parallel")
PAIRS = [(a,b) for a in POLICIES for b in
         (("Link","Parallel") if a=="Follow" else ("Link",)) + (a+"Shift",a+"Rank")]
STAGES = {"build","titles","search","first","pool",*POLICIES}
SEED, DRAWS = 645, 20000


def same(actual, expected, where):
    # Keep JSON integers distinct from floats and booleans, including nested coordinates.
    def encoded(obj):
        return json.dumps(obj, sort_keys=True, allow_nan=False)
    require(encoded(actual) == encoded(expected), where)


def expand(records, first):
    """Only visible strings and F626 choices enter the expansion."""
    order = first["order"]
    link = first["ranking"]["Link"]
    a,b = order[:2]
    titles = {i:base.title(records[i-1]) for i in order}
    entrant = next((i for i in order[4:] if i in link), None)
    fixed = {a,b}.union(first["linked"])
    protected = [i for i in link if i in fixed]
    open_slots = [j for j,x in enumerate(link) if x not in fixed]
    victim = link[open_slots[-1]] if open_slots else None
    banned = {titles[i] for i in link+[b]}
    candidates = set(first["eligible"]) - set(first["asked"]) - set(first["linked"])
    pool = [i for i in order if i in candidates and titles[i] not in banned]
    ranks = {"Link":link}
    row = {k:first[k] for k in ("case","order","reads","eligible","asked","linked")}
    row.update(entrant=entrant, pool=pool, protected=protected, victim=victim, ranking=ranks)
    for arm, source in (("Follow", entrant or b), ("Parallel", b)):
        body = base.words(records[source-1].partition("\n")[2])
        # Compare contiguous token slices, independently of the ranker's padded strings.
        def named(i):
            phrase = titles[i].split()
            return any(body[j:j+len(phrase)] == phrase for j,w in enumerate(body) if w == phrase[0])
        mentions = [i for i in first["eligible"] if named(i)]
        matches = [i for i in mentions if i in pool]
        pick = shift = rank = None
        if victim is not None and len(pool) > 1 and matches:
            pick, rank = matches[0], pool[0]
            rotated = pool[len(pool)//2:] + pool[:len(pool)//2]
            shift = rotated[pool.index(pick)]
        row[arm] = dict(source=source, named=mentions, matches=matches, pick=pick, shift=shift, rank=rank)
        for name, value in ((arm,pick), (arm+"Shift",shift), (arm+"Rank",rank)):
            chosen = list(link)
            if value is not None:
                chosen[open_slots[-1]] = value
            require(len(set(chosen)) == len(chosen) == 4 and set(protected) <= set(chosen),
                    (first["case"], name, "protected membership"))
            ranks[name] = chosen
    return row


def work(records, row):
    sizes = {j:len(r.encode()) for j,r in enumerate(records,1)}
    returned = {a:sum(sizes[i] for i in rank) for a,rank in row["ranking"].items()}
    total = dict(source_bytes=sum(sizes.values()), returned=returned,
                 title_bytes=sum(len(r.split("\n",1)[0].encode()) for r in records))
    for arm in POLICIES:
        trace = row[arm]
        n = len(row["eligible"])
        cost = total[arm] = dict(windows=row["reads"], addresses=len(records), checks=len(records)-1,
            question_checks=n, anchor_checks=n, second_checks=n, trigger=int(trace["pick"] is not None),
            shift_match=int(trace["shift"] in trace["matches"]),
            rank_match=int(trace["rank"] in trace["matches"]),
            rank_collision=int(trace["rank"] is not None and trace["pick"] == trace["rank"]))
        for stage,j in (("anchor",row["order"][0]), ("second",trace["source"])):
            body = records[j-1].partition("\n")[2]
            cost[stage+"_reads"] = 1
            cost[stage+"_bytes"] = len(body.encode())
            cost[stage+"_tokens"] = len(base.words(body))
    return total


def costs(bills, times):
    require(all(t.keys() == STAGES and all(type(x) is int and x >= 0 for x in t.values())
                for t in times), "CPU timing records")
    def add(rows):
        if isinstance(rows[0], int):
            return sum(rows)
        return {k:add([r[k] for r in rows]) for k in rows[0]}
    result = add(bills)
    result["us"] = {k:np.percentile(np.array([t[k] for t in times])/1000, [50,95]).tolist()
                    for k in sorted(STAGES)}
    return result


def read_graph(raw, gold, edges):
    addresses = {r["idx"]:j for j,r in enumerate(raw["paragraphs"],1)}
    visited, ordered = [], []
    for step in raw["question_decomposition"]:
        dest = addresses[step["paragraph_support_idx"]]
        for ref in re.finditer(r"#([0-9]+)",step["question"]):
            src = visited[int(ref[1])-1]
            ordered.append((src,dest))
        visited.append(dest)
    require(len(ordered) == len(edges) and set(ordered) == edges and set(visited) == gold,
            (raw["id"], "ordered graph"))
    return ordered


def annotate(row, gold, graph, bodies):
    ranks = row["ranking"]
    first = set(ranks["Link"])
    flat = set(row["order"][:4])
    a,b = row["order"][:2]
    entrant, victim = row["entrant"], row["victim"]
    scores, changes = {}, {}
    for arm,rank in ranks.items():
        chosen = set(rank)
        hits = [j for j,i in enumerate(rank,1) if i in gold]
        scores[arm] = dict(all=int(len(hits)==len(gold)), any=int(bool(hits)),
                           first=int(1 in hits), recall=len(hits)/len(gold), rr=1/hits[0] if hits else 0)
        broken, completed = [], []
        for edge in sorted(graph):
            previous, current = set(edge) <= first, set(edge) <= chosen
            if previous != current:
                (completed if current else broken).append(edge)
        added = (chosen & gold) - first
        changes[arm] = dict(added=sorted(added), displaced=sorted((first & gold) - chosen),
                            restored=sorted(added & flat), broken=broken, completed=completed)

    # One replacement can fix a miss only if exactly one support is absent after eviction.
    needed = gold - (first - {victim})
    def possible(candidates):
        return (not scores["Link"]["all"] and victim is not None and len(row["pool"]) >= 2
                and len(needed)==1 and needed.issubset(candidates))
    follow = row["Follow"]["pick"]
    switched = set(ranks["Follow"]) != set(ranks["Parallel"])
    chain = (scores["Follow"]["all"] and not scores["Parallel"]["all"] and
             (a,entrant) in graph and (entrant,follow) in graph)
    flags = dict(anchor_gold=a in gold, entrant=entrant is not None, saturated=victim is None,
                 blocked=len(gold.union(row["protected"])) > 4, switch=switched, chain=chain,
                 duplicate=entrant is not None and bodies[entrant-1] == bodies[b-1],
                 miss=not scores["Link"]["all"], repair=possible(row["pool"]))
    counts = Counter(bodies)
    for arm in POLICIES:
        t = row[arm]
        flags[arm+"_duplicate"] = counts[bodies[t["source"]-1]] > 1
        flags[arm+"_match"] = len(t["matches"]) > 0
        flags[arm+"_trigger"] = t["pick"] is not None
        flags[arm+"_good"] = t["pick"] in gold
        flags[arm+"_repair"] = possible(t["matches"])
    return dict(case=row["case"], gold=sorted(gold), ranking=ranks, links=graph, scores=scores,
                changes=changes, flags={k:int(v) for k,v in flags.items()})


def intervals(clusters, deltas):
    """Common integer draws. Multiply cluster multiplicities by their question and gain counts."""
    k = len(set(clusters))
    table = np.vstack([np.bincount(clusters)] +
                      [np.bincount(clusters, weights=d) for d in deltas.T]).T.astype(np.int64)
    rng = np.random.default_rng(SEED)
    values = np.empty((DRAWS,deltas.shape[1]))
    for start in range(0,DRAWS,250):
        sample = rng.integers(k, size=(250,k))
        weighted = np.bincount((sample + k*np.arange(250)[:,None]).ravel(),
                               minlength=250*k).reshape(250,k) @ table
        values[start:start+250] = weighted[:,1:] / weighted[:,:1]
    return np.percentile(values*100, [2.5,97.5], axis=0).T.tolist()


def summarize(rows, primary=False):
    unique = {}
    cluster = [unique.setdefault(r["cluster"],len(unique)) for r in rows]
    hits = {a:[set(r["gold"]).intersection(r["ranking"][a]) for r in rows] for a in ARMS}
    solved = {a:np.array([int(s == set(r["gold"])) for s,r in zip(hits[a],rows)]) for a in ARMS}
    def totals(ix):
        return {a:dict(n=len(ix), supports=sum(len(hits[a][j]) for j in ix),
                       all=int(solved[a][ix].sum()), any=sum(bool(hits[a][j]) for j in ix),
                       first=sum(rows[j]["ranking"][a][0] in hits[a][j] for j in ix)) for a in ARMS}
    deltas = np.stack([solved[a]-solved[b] for a,b in PAIRS],axis=1)
    if primary:
        ci = intervals(cluster,deltas)
    pairs = {arm:{} for arm in POLICIES}
    for i,(a,b) in enumerate(PAIRS):
        v = deltas[:,i]
        pair = pairs[a][b] = dict(gained=int((v==1).sum()),lost=int((v==-1).sum()),
            common=int((solved[a]&solved[b]).sum()), net=int(v.sum()),
            added=sum(len(x-y) for x,y in zip(hits[a],hits[b])),
            displaced=sum(len(y-x) for x,y in zip(hits[a],hits[b])))
        if primary:
            pair["ci95_pp"] = ci[i]
    indexes = {k:[i for i,r in enumerate(rows) if r["flags"][k]] for k in rows[0]["flags"]}
    changes = {a:{k:sum(len(r["changes"][a][k]) for r in rows) for k in rows[0]["changes"][a]}
               for a in ARMS}
    return dict(n=len(rows), clusters=len(unique), totals=totals(list(range(len(rows)))),
                paired=pairs, flags={k:len(v) for k,v in indexes.items()},
                by_flag={k:totals(ix) for k,ix in indexes.items()}, changes=changes)


def conclusion(groups):
    primary = groups["primary"]
    pairs = primary["paired"]["Follow"]
    positive = min(p["ci95_pp"][0] for p in pairs.values()) > 0
    retained = groups["all"]["totals"]["Follow"]["all"] >= 835
    opportunities = primary["flags"]["switch"]
    chain = primary["flags"]["chain"]
    losses = pairs["Parallel"]["lost"]
    passed = positive and retained and opportunities != 0
    return dict(positive=positive, retained=retained, opportunities=opportunities,
                gains_with_chain=chain, losses=losses, inconclusive=opportunities==0,
                passed=passed, chain_specific=passed and chain>losses)


def source_hashes(vectors, flat, sources, links, spec, proof):
    public = sources/"musique/musique_ans_v1.0_dev.jsonl"
    files = dict(musique=public, flat=flat, index=vectors/"index.json", vectors=vectors/"vectors.npy",
                 meta=vectors/"meta.json", ranks=links/"ranks.jsonl", summary=links/"summary.json",
                 reference=links/"audit.json", spec=spec, plan=spec.with_suffix(".md"))
    hashes = {k:base.digest(f) for k,f in files.items()}
    require(hashes["reference"] == proof["reference"] == PIN, "F626 evidence")
    original = load(links/"audit.json")
    same(proof["replay"], {k:v for k,v in original.items() if k != "sha256"}, "F626 admission")
    require(all(hashes[k] == h for k,h in base.PINNED.items()) and
            all(hashes[k] == original["sha256"][k] for k in (*base.PINNED,"ranks","summary")),
            "source or prior ranking hashes")
    require(hashes["plan"] == load(spec)["plan_sha256"], "F645 plan")
    return public, hashes


def replay(raw, flat, initial, index, vectors, expanded, scores, cost):
    # F626's independent CPU checker reconstructs every window dot, ranking, title
    # representative and cue. Only the visible paragraph strings and first-stage
    # selections enter expand(). No F645 ranker or scorer is imported here.
    records = [p["title"]+"\n"+p["paragraph_text"] for p in raw["paragraphs"]]
    key = raw["id"]
    predicted = expand(records,initial)
    same(expanded,predicted,(key,"selection and controls"))
    same(cost,work(records,predicted),(key,"body reads, scans and bytes"))
    gold, edges, baseline = base.check_row(raw,initial,flat,index,vectors)
    graph = read_graph(raw,gold,edges)
    trial = annotate(predicted,gold,graph,[p["paragraph_text"] for p in raw["paragraphs"]])
    same(scores,trial,(key,"official supports, graph, metrics and changes"))
    trial["cluster"] = " ".join(base.words(raw["question"]))
    delta = baseline["Link"]["all"] - baseline["Flat"]["all"]
    return trial, delta


def run(vectors, flat, sources, links, out, spec):
    proof = verify(out,spec)
    public, inputs = source_hashes(vectors,flat,sources,links,spec,proof)
    files = {k:base.digest(out/k) for k in ("qualification.json","ranks.jsonl","work.json",
                                           "scores.jsonl","summary.json")}
    frozen = load(out/"work.json")
    require(frozen["ranks_sha256"] == files["ranks.jsonl"], "work and ranking hashes")
    index = load(vectors/"index.json")
    bank = np.load(vectors/"vectors.npy", mmap_mode="r", allow_pickle=False)
    previous = (r for r in base.lines(flat) if r["dataset"] == "musique")
    rows, seen, differences = [], set(), Counter()
    for raw, old, first, rank, marks, bill, _ in zip(
            base.lines(public), previous, base.lines(links/"ranks.jsonl"),
            base.lines(out/"ranks.jsonl"), base.lines(out/"scores.jsonl"),
            frozen["cost"], frozen["timing_ns"], strict=True):
        trial, delta = replay(raw,old,first,index,bank,rank,marks,bill)
        require(trial["case"] not in seen, "duplicate history")
        seen.add(trial["case"])
        rows.append(trial)
        differences[delta] += 1
    edges = sum(len(r["links"]) for r in rows)
    require(len(rows) == 2417 and edges == 3987 and differences[1] == 209 and differences[-1] == 7
            and Counter(len(r["gold"]) for r in rows)=={2:1252,3:760,4:405}, "history coverage")
    charges = costs(frozen["cost"], frozen["timing_ns"])
    same(charges, frozen["summary"], "work totals and latency percentiles")
    for name in POLICIES:
        q = charges[name]
        require(q["windows"] == 48320 and q["addresses"] == 48315 and q["checks"] == 45898 and
                q["question_checks"] == q["anchor_checks"] == q["second_checks"] == 42084 and
                q["anchor_reads"] == q["second_reads"] == 2417 and q["anchor_bytes"] == 1125224,
                (name, "matched schedule"))
    groups = {"all":summarize(rows),
              "primary":summarize([r for r in rows if len(r["gold"]) > 2], True)}
    for n in (2,3,4):
        groups[str(n)] = summarize([r for r in rows if len(r["gold"]) == n])
    require(groups["all"]["clusters"] == 2410 and groups["all"]["flags"]["entrant"] == 467 and
            [groups[k]["totals"]["Link"]["all"] for k in ("all","2","3","4")] == [835,692,134,9],
            "F626 reference outcomes")
    decision = conclusion(groups)
    hashes = {k+"_sha256":files[k+ext] for k,ext in
              (("ranks",".jsonl"),("scores",".jsonl"),("work",".json"))}
    expected = dict(**hashes, seed=SEED, draws=DRAWS, missing=0, over_budget=0, edges=edges,
                    groups=groups, decision=decision, passed=decision["passed"])
    same(load(out/"summary.json"), expected, "groups, paired bootstrap and decision")
    if decision["inconclusive"]:
        message = "No distinct choices on the primary questions."
    elif not decision["passed"]:
        message = "Follow missed the primary retrieval criterion."
    elif decision["chain_specific"]:
        message = "Follow passed both the retrieval and directed-chain criteria."
    else:
        message = "Follow passed the retrieval criterion only."
    save(out/"audit.json",dict(**expected, files=files, inputs=inputs, work=charges, conclusion=message))
    print("F645 independent replay",decision,message,flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 7:
        sys.exit("usage: python -m e5_memory.expand_audit VECTORS FLAT SOURCES LINKS OUT SPEC")
    run(*map(Path,sys.argv[1:]))

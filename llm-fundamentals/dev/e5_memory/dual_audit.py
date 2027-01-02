"""F632 independent CPU recount from canonical IDs and the frozen F624 tables."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from .graph_audit import PINNED, digest
from .growth_audit import GROUPS, SCALES, addresses, inputs


TREES = ("Time", "Near")
WIDE = ("WideTime", "WideNear")
ROUTES = (*TREES, *WIDE, "Dual")
N = SCALES[-1]


def check(ok, where):
    if not ok:
        raise ValueError(f"F632 audit mismatch at {where}")


def load(path):
    return json.loads(path.read_bytes())


def placements():
    ids = np.arange(N, dtype=np.int64)
    shuffled = np.random.default_rng(632).permutation(N)
    return dict(original=ids, last=np.r_[ids[1024:], ids[:1024]], shuffle=shuffled,
                half=np.r_[shuffled[N//2:], shuffled[:N//2]])


def timing(durations):
    return dict(total=sum(durations), mean=float(np.mean(durations)),
                p50=float(np.median(durations)), p95=float(np.percentile(durations, 95)),
                max=max(durations))


def budget(version, n, stats):
    d = SCALES.index(n)
    roots = [30, 31, 31, 31, 31] + [30]*d + [2]
    sizes = [((n+30) >> h)-30 for h in range(len(roots))]
    middle = 103-9*d-int(d == 0)
    check(version["n"] == n and version["wide"] == [{"1": 47, "2": middle}, 88], (n, "widths"))
    joins = np.zeros(n, np.int64)
    for h in range(1, len(sizes)):
        # First parent at height h arrives on write 31*2**h - 30.
        joins[31*(2**h-1)::2**h] += 1
    for arm in TREES:
        ns, merges, dots = stats[arm][:n].T
        check((ns > 0).all() and np.array_equal(merges, joins) and
              np.array_equal(dots, joins*(31 if arm == "Near" else 0)), (n, arm, "write log"))
        bill = version["bills"][arm]
        check(bill["roots"] == roots == list(map(len, version["roots"][arm])) and
              bill["levels"] == sizes == [k for k, _ in version["seals"][arm]] and
              bill["merges"] == sum(sizes)-n == int(joins.sum()) and
              bill["comparisons"] == int(dots.sum()) and bill["total_vectors"] == sum(sizes)
              and bill["bytes"] == sum(sizes)*3104 and bill["reads"] == 352+94*d and
              bill["update_total_s"] == ns.sum()/1e9 and
              bill["allocated_bytes"] == sum((k+127)//128 for k in sizes)*128*3104,
              (n, arm, "version"))
    counts = {}
    for arm in (*TREES, *WIDE):
        widths = [4, 47, middle, 88] if arm in WIDE else [4, 16, 16, 32]
        levels = roots.copy()
        for h in range(len(roots)-1, 0, -1):
            levels[h-1] += 2*min(levels[h], widths[min(h, 3)])
        counts[arm] = levels
    counts["Dual"] = [2*x for x in counts["Time"]]
    for arm in (*WIDE, "Dual"):
        check((sum(counts[arm]), counts[arm][0]) == (704+188*d, 124), (n, arm, "budget"))
    return counts, sum(roots), sum(sizes)


def results(rows, reference, x, cues, pos, name, n, costs, counts, roots, nodes):
    tally = {}
    for arm in ROUTES:
        candidates = counts[arm]
        durations, distinct = [], []
        for i, r in enumerate(rows):
            key = name, n, i, arm
            v = r[arm]
            ids = v["leaves"]
            check(v["counts"] == candidates and v["reads"] == sum(candidates)
                  and type(v["ns"]) is int and v["ns"] > 0, (key, "work"))
            check(addresses(ids, N, len(ids)) and addresses(v["ranking"], N, 4) and
                  np.all(np.diff(pos[ids]) > 0) and pos[ids[-1]] < n, (key, "visible leaves"))
            if arm == "Dual":
                left, right = r["Time"], r["Near"]
                check(set(ids) == set(left["leaves"]) | set(right["leaves"])
                      and v["fusion_ns"] > 0 and v["ns"] == left["ns"]+right["ns"]+v["fusion_ns"],
                      (key, "union or fusion timing"))
            else:
                check(len(ids) == candidates[0], (key, "scored leaves"))
            scores = np.einsum("ij,j->i", x[ids], cues[i], dtype=np.float64, optimize=False)
            top = np.argsort(-scores, kind="stable")[:4]
            check(v["ranking"] == [ids[j] for j in top] and
                  np.array_equal(v["scores"], scores[top]), (key, "terminal ranking"))
            ref = reference[n, i]
            check(set(ref["Flat"]["ranking"]) & set(ids) <= set(v["ranking"]), (key, "flat hit"))
            if name == "original" and arm in TREES:
                check(ref[arm]["ranking"] == v["ranking"], (key, "F624 replication"))
            durations.append(v["ns"])
            distinct.append(len(ids))
        gross = candidates[0]
        unique = float(np.mean(distinct))
        paths = 2 if arm == "Dual" else 1
        item = dict(reads=sum(candidates), leaves=gross, child_pointers=sum(candidates)-roots*paths,
                    unique_mean=unique, duplicate_mean=gross-unique, ns=timing(durations),
                    bytes=nodes*3104*paths, build=0 if arm.endswith("Time") else (nodes-n)*31)
        if arm == "Dual":
            item["fusion_ns"] = timing([r[arm]["fusion_ns"] for r in rows])
            item["shared_leaves_bytes"] = (2*nodes-n)*3104
        for k, v in item.items():
            check(costs[arm][k] == v, (name, n, arm, k))
        tally[arm] = dict(**item, duplicate_total=gross*len(rows)-sum(distinct))
    return tally


def group(panel, indices, rows, reference, n, saved):
    check(saved["queries"] == len(indices), (n, "group count"))
    result = dict(queries=len(indices))
    full = {}
    for arm in ("Flat", *ROUTES):
        hits, some = set(), 0
        for i in indices:
            gold = set(panel[i]["support"])
            row = reference[n, i] if arm == "Flat" else rows[i]
            found = gold.intersection(row[arm]["ranking"])
            some += bool(found)
            if found == gold:
                hits.add(i)
        full[arm] = hits
        base = full["Flat"]
        item = dict(kept=len(base & hits), lost=len(base-hits), gained=len(hits-base),
                    all=len(hits), any=some)
        for k, v in item.items():
            check(saved[arm][k] == v, (n, indices[0], arm, k, v))
        result[arm] = item
    check((full["Dual"] & base) == ((full["Near"] | full["Time"]) & base)
          or len(panel[indices[0]]["support"]) > 1, (n, "single-target union"))
    return result, full


def compare(panel, full):
    exact = full["Flat"]
    articles = sorted({panel[i]["article"] for i,p in enumerate(panel) if p["group"] == "old"})
    check(len(exact) == 580 and len(articles) == 43, "exact endpoint coverage")
    freq = np.random.default_rng(624).multinomial(43, [1/43]*43, size=20000)
    def per_article(ids):
        return np.bincount([articles.index(panel[i]["article"]) for i in ids], minlength=43)
    n = freq @ per_article(exact)
    check(n.min() > 0, "no exact successes in resample")
    result = {}
    for arm in WIDE:
        gained = exact & (full["Dual"]-full[arm])
        lost = exact & (full[arm]-full["Dual"])
        samples = freq @ (per_article(gained)-per_article(lost))
        result[arm] = dict(gained=len(gained), lost=len(lost), net=len(gained)-len(lost),
                           ci95_pp=np.percentile(100*samples/n, [2.5, 97.5]).tolist())
    return result


def check_placement(cases, summary, panel, shuffle):
    early = set(shuffle[:N//2])
    for name, orders in cases.items():
        base = orders["original"]["Flat"]
        first = {i for i in base if panel[i]["support"][0] in early}
        for arm in ROUTES:
            result = summary["stability"][name][arm]
            wins = {k:v[arm] & base for k,v in orders.items()}
            check(result["every"] == len(set.intersection(*wins.values())) and
                  result["ever"] == len(set.union(*wins.values())), (name, arm, "intersection"))
            earlier = (wins["shuffle"] & first) | (wins["half"] - first)
            later = (wins["half"] & first) | (wins["shuffle"] - first)
            for k in ("last","shuffle","half","early_to_late"):
                x,y = (earlier,later) if k=="early_to_late" else (wins["original"],wins[k])
                check(result[k]==dict(both=len(x&y), lost=len(x-y), gained=len(y-x),
                                      neither=len(base-x-y)), (name,arm,k,"paired outcomes"))


def run(prior, out):
    check(all(digest(prior/f) == h for f, h in PINNED.items()), "F624 inputs")
    x, cues, reference = inputs(prior)
    panel = load(prior/"panel.json")
    groups = {k: [i for i,p in enumerate(panel) if p["group"] == k] for k in GROUPS}
    first = {}
    for i in groups["old"]:
        first.setdefault(panel[i]["support"][0], i)
    groups["first"] = list(first.values())
    check(len(first) == 192, "first cues")
    replay, summary = load(out/"replay.json"), load(out/"summary.json")
    check((summary["draws"], summary["seed"]) == (20000, 624), "article bootstrap")
    schedules = placements()
    check(replay.keys() == summary["orders"].keys() == schedules.keys(), "placement coverage")
    mapping = load(out/"qualification.json")["placement"]["sha256"]
    orders, pairs = {}, {}
    cases = {k:{} for k in ("old", "first", "newer")}
    for name, order in schedules.items():
        folder, proof = out/name, replay[name]
        pos = np.argsort(order)
        check(np.array_equal(order[pos], np.arange(N)) and
              sha256(order.tobytes()).hexdigest() == mapping[name], (name, "placement mapping"))
        files = ("results.jsonl", "versions.json", "Time.npy", "Near.npy")
        check(proof["files"] == {k:digest(folder/k) for k in files}, (name, "replay hashes"))
        stats = {a:np.load(folder/(a+".npy"), allow_pickle=False) for a in TREES}
        check(all(v.shape == (N, 3) and v.dtype == np.int64 for v in stats.values()), name)
        versions = load(folder/"versions.json")
        sizes = SCALES if name == "original" else (N,)
        saved = summary["orders"][name]
        check(versions.keys() == saved.keys() == set(map(str, sizes)), (name, "versions"))
        orders[name] = {}
        count = 0
        with (folder/"results.jsonl").open() as stream:
            for n in sizes:
                prefix = saved[str(n)]
                rows = [json.loads(next(stream)) for _ in range(934 if n == N else 766)]
                check(all((r["n"], r["i"]) == (n, i) for i, r in enumerate(rows)), (name, n, "keys"))
                count += len(rows)
                work = budget(versions[str(n)], n, stats)
                cost = results(rows, reference, x, cues, pos, name, n, prefix["cost"], *work)
                current = orders[name][str(n)] = dict(cost=cost)
                for label, indices in groups.items():
                    if label in ("first", "newer") and n != N:
                        continue
                    current[label], full = group(panel, indices, rows, reference, n, prefix[label])
                    if n == N and label in cases:
                        cases[label][name] = full
                        for arm in ROUTES:
                            use = TREES if arm=="Dual" else (arm.removeprefix("Wide"),)
                            waiting = set().union(*(order[versions[str(n)]["roots"][a][0]] for a in use))
                            direct = sum(panel[i]["support"][0] in waiting for i in full["Flat"])
                            check(prefix[label][arm]["direct"]==direct, (name,label,arm,"direct access"))
                    if n == N and label == "old":
                        pairs[name] = compare(panel, full)
                        for a, pair in pairs[name].items():
                            m = prefix[label][a]
                            delta = m["dual_delta"]
                            check(all(m["to_dual"][k] == pair[k] for k in ("gained", "lost"))
                                  and delta["articles"] == 43 and delta["point"] == pair["net"]/580
                                  and np.allclose(np.array(delta["ci95"])*100, pair["ci95_pp"],
                                                  atol=1e-12, rtol=0), (name, a, "paired interval"))
            check(next(stream, None) is None and count == proof["count"], (name, "query coverage"))
    check_placement(cases, summary, panel, schedules["shuffle"])
    original = orders["original"][str(N)]["old"]
    check(original["Dual"]["kept"] == 381, "published union")
    primary = all(v["ci95_pp"][0] > 0 for v in pairs["original"].values())
    robust = primary and all(v["net"] >= 0 for k in pairs if k != "original" for v in pairs[k].values())
    decision = dict(primary=primary, robust=robust, access=original["Dual"]["kept"] >= 522)
    check(all(summary["decision"][k] is v for k,v in decision.items()), ("decision", decision))
    audit = dict(orders=orders, comparisons=pairs, decision=decision, queries=9098,
                 summary_sha256=digest(out/"summary.json"), replay_sha256=digest(out/"replay.json"))
    (out/"audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print("F632 verified 9098 requests and all placements", decision)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -B -m e5_memory.dual_audit PRIOR OUT")
    run(*map(Path, sys.argv[1:]))

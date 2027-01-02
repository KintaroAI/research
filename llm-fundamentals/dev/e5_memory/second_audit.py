"""F633 independent recount from F624 vectors and F632 terminal lists."""
import json
from pathlib import Path
import sys

import numpy as np

from .campaign import verify
from .dual_audit import placements
from .graph_audit import PINNED, digest, load
from .growth_audit import GROUPS, SCALES, addresses, inputs


N = SCALES[-1]
DIRECTIONS = ("Time", "Near")


def check(ok, where):
    if not ok:
        raise ValueError(f"F633 audit mismatch at {where}")


def schedules(count):
    rng = np.random.default_rng(633)
    pi = np.array([rng.permutation(count) for _ in range(64)])
    first = np.random.default_rng(634).integers(2, size=(64, count//2)) == 0
    return pi, first


def permissions(scores, pi, coin):
    """Compute first arrivals in parallel across schedules, then invert to query IDs."""
    chosen = {"First": np.ones_like(coin), "Coin": coin}
    for values, lo, hi in ((scores[:, 0], "Low", "High"),
                           (scores[:, 0]-scores[:, 1], "Small", "Large")):
        x = values[pi]
        chosen[lo], chosen[hi] = np.ones_like(coin), np.ones_like(coin)
        for t in range(2, x.shape[1], 2):
            # Exclude the current pair. Both positions of every prior pair enter.
            threshold = np.median(x[:, max(0, t-64):t], axis=1)
            chosen[lo][:, t//2] = x[:, t] < threshold
            chosen[hi][:, t//2] = x[:, t] > threshold
    inverse = pi.argsort(axis=1)
    return {k: np.take_along_axis(np.stack((v, ~v), axis=2).reshape(pi.shape), inverse, axis=1)
            for k, v in chosen.items()}


def terminals(rows, name, n, pos, x, cues, reference, panel):
    """Recalculate narrow scores and fuse by score then position in this placement."""
    dots = 352 + 94*SCALES.index(n)
    hits = {k: [] for k in ("Flat", *DIRECTIONS, "Dual")}
    for i, row in enumerate(rows):
        key = name, n, i
        check((row["n"], row["i"]) == (n, i), (key, "trace key"))
        ref = reference[n, i]
        pool = {}
        for arm in DIRECTIONS:
            item = row[arm]
            ids = item["ranking"]
            check(addresses(ids, N, 4) and max(pos[ids]) < n and item["reads"] == dots,
                  (key, arm, "visible path"))
            s = np.einsum("ij,j->i", x[ids], cues[i], dtype=np.float64, optimize=False)
            check(np.array_equal(item["scores"], s) and
                  np.array_equal(np.lexsort((pos[ids], -s)), np.arange(4)), (key, arm, "scores"))
            if name == "original":
                check(ids == ref[arm]["ranking"] and dots == ref[arm]["reads"], (key, arm, "F624"))
            pool.update(zip(ids, s))
        top = sorted(pool, key=lambda j: (-pool[j], pos[j]))[:4]
        dual = row["Dual"]
        check(top == dual["ranking"] and np.array_equal(dual["scores"], [pool[j] for j in top])
              and dual["reads"] == 2*dots, (key, "fusion or duplicate charge"))
        gold = set(panel[i]["support"])
        for arm, values in hits.items():
            ids = (ref if arm == "Flat" else row)[arm]["ranking"]
            values.append((gold.issubset(ids), bool(gold.intersection(ids))))
    return {k: np.asarray(v, dtype=int) for k, v in hits.items()}, dots


def intervals(panel, keys, exact, outcomes):
    """Bootstrap the method means, with the eligibility denominator redrawn by article."""
    articles = [panel[i]["article"] for i in keys]
    labels = sorted(set(articles))
    check(len(labels) == 43, "article coverage")
    by = [labels.index(k) for k in articles]
    freq = np.random.default_rng(624).multinomial(43, [1/43]*43, size=20000)
    result = {k: {} for k in outcomes}
    for field, baseline in [("vs_expected", "Expected"), ("vs_coin", "Coin"),
                            ("vs_first", "First"), ("vs_expected_all", "Expected")]:
        mask = np.ones_like(exact) if field.endswith("_all") else exact
        total = freq @ np.bincount(by, weights=mask, minlength=43)
        check(total.min() > 0, "empty article sample")
        for k, v in outcomes.items():
            d = (v-outcomes[baseline])*mask
            samples = (freq @ np.bincount(by, weights=d, minlength=43))/total
            result[k][field] = dict(articles=43, point=float(d.sum()/mask.sum()),
                                    ci95=np.percentile(samples, [2.5, 97.5]).tolist())
    return result


def spread(values):
    return dict(mean=float(values.mean()), lo=float(values.min()), hi=float(values.max()))


def evaluate(panel, group, keys, hits, direction, choices, pi, saved, where):
    exact = hits["Flat"][keys, 0]
    base = hits[direction][keys]
    extra = hits["Dual"][keys]-base
    available = np.zeros(pi.shape[1], dtype=int)
    available[keys] = exact*extra[:, 0]
    check(available.min() >= 0, (where, group, "loss of exact support"))
    pairs = available[pi]
    oracle = np.maximum(pairs[:, ::2], pairs[:, 1::2]).sum(axis=1)
    initial, gap = int(exact @ base[:, 0]), int(available.sum())
    result = dict(queries=len(keys), flat=int(exact.sum()), opportunities=gap,
                  oracle=spread(initial+oracle))
    check(all(saved[k] == v for k, v in result.items()), (where, group, "oracle or support"))
    outcomes = {}
    for method, spends in choices.items():
        visit = spends[:, keys]
        all_hits = base[:, 0] + visit*extra[:, 0]
        any_hits = base[:, 1] + visit*extra[:, 1]
        kept = (all_hits*exact).sum(axis=1)
        outcomes[method] = all_hits.mean(axis=0)
        if spends.shape == pi.shape:
            check(np.all(kept <= initial+oracle), (where, group, method, "oracle bound"))
        effect = all_hits-base[:, 0]
        item = dict(kept=float(kept.mean()), all=float(all_hits.sum(axis=1).mean()),
                    any=float(any_hits.sum(axis=1).mean()), visits=float(visit.sum(axis=1).mean()),
                    improved=float(effect.clip(min=0).sum(axis=1).mean()),
                    worse=float(-effect.clip(max=0).sum(axis=1).mean()),
                    same=float(visit[:, extra[:, 0] == 0].sum(axis=1).mean()), spread=spread(kept),
                    recovered=float((kept.mean()-initial)/gap) if gap else None)
        for field, value in item.items():
            check(saved[method][field] == value, (where, group, method, field, value))
        result[method] = item
    if group == "old":
        for k, fields in intervals(panel, keys, exact, outcomes).items():
            for field, ci in fields.items():
                target = saved[k][field]
                check(target["articles"] == 43 and target["point"] == ci["point"] and
                      np.allclose(target["ci95"], ci["ci95"], rtol=0, atol=1.e-12), (where, k, field))
                result[k][field] = ci
    return result


def run(prior, trace, out, spec):
    verify(out, spec)
    check(all(digest(prior/f) == h for f, h in PINNED.items()), "F624 inputs")
    x, cues, reference = inputs(prior)
    panel = load(prior/"panel.json")
    proof, replay = load(trace/"audit.json"), load(trace/"replay.json")
    check(proof["queries"] == 9098 and proof["replay_sha256"] == digest(trace/"replay.json") and
          proof["summary_sha256"] == digest(trace/"summary.json"), "F632 audit")
    summary = load(out/"summary.json")
    check(summary["schedules"] == 64 and summary["draws"] == 20000 and
          summary["seeds"] == dict(order=633, coin=634, articles=624), "resampling metadata")
    orders, seen = {}, set()
    maps = placements()
    check(summary["orders"].keys() == maps.keys() == replay.keys(), "placement coverage")
    with np.load(out/"permissions.npz", allow_pickle=False) as archive:
        for name, order in maps.items():
            pos = np.argsort(order)
            path = trace/name/"results.jsonl"
            files = replay[name]["files"]
            check(path.name in files and all(digest(trace/name/f) == h for f, h in files.items()),
                  (name, "trace hash"))
            sizes = SCALES if name == "original" else (N,)
            saved = summary["orders"][name]
            check(saved.keys() == set(map(str, sizes)), (name, "versions"))
            orders[name] = {}
            with path.open() as stream:
                for n in sizes:
                    count = 934 if n == N else 766
                    rows = [json.loads(next(stream)) for _ in range(count)]
                    hits, dots = terminals(rows, name, n, pos, x, cues, reference, panel)
                    pi, coin = schedules(count)
                    groups = {k: [i for i in range(count) if panel[i]["group"] == k]
                              for k in GROUPS if n == N or k != "newer"}
                    block = orders[name][str(n)] = {}
                    for arm in DIRECTIONS:
                        where = f"{name}_{n}_{arm}"
                        scores = np.array([r[arm]["scores"] for r in rows])
                        choices = permissions(scores, pi, coin)
                        for method, p in choices.items():
                            key = f"{where}_{method}"
                            seen.add(key)
                            logged = archive[key]
                            check(logged.dtype == np.bool_ and np.array_equal(p, logged) and
                                  np.all(p.sum(axis=1) == count//2), key)
                        choices.update({m: np.full((1, count), v)
                                        for m, v in [("Expected", .5), ("Never", 0), ("Always", 1)]})
                        target = saved[str(n)][arm]
                        block[arm] = dict(work=dots*count*3//2, solo=dots*count,
                                          dual=2*dots*count, extra=count//2)
                        check(all(target[k] == v for k, v in block[arm].items()), (where, "total cost"))
                        for group, keys in groups.items():
                            block[arm][group] = evaluate(panel, group, keys, hits, arm, choices,
                                                         pi, target[group], where)
                check(next(stream, None) is None, (name, "extra requests"))
        check(seen == set(archive.files) and len(seen) == len(archive.files), "permission coverage")
    selection = load(out/"selection.json")
    check(selection["arrays"] == len(seen) and selection["sha256"] == digest(out/"permissions.npz"),
          "selection hash")
    endpoints = {k: v[str(N)]["Time"]["old"] for k, v in orders.items()}
    old = endpoints["original"]
    check(old["flat"] == 580 and
          [old[k]["kept"] for k in ("Never", "Always", "Expected")] == [267, 381, 324],
          "endpoint controls")
    recovery = (old["Low"]["kept"]-267)/114
    primary = old["Low"]["vs_expected"]["ci95"][0] > 0 and recovery >= .60
    robust = primary and all(v["Low"]["kept"] > v["Expected"]["kept"]
                             for k, v in endpoints.items() if k != "original")
    decision = dict(primary=primary, robust=robust)
    check(all(summary["decision"][k] is v for k, v in decision.items()), ("decision", decision))
    audit = dict(orders=orders, decision=decision, recovery=recovery, permissions=len(seen),
                 trace_audit_sha256=digest(trace/"audit.json"), summary_sha256=digest(out/"summary.json"),
                 permissions_sha256=digest(out/"permissions.npz"))
    (out/"audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n")
    print("F633 permission arrays and scores verified", len(seen), decision)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: python -B -m e5_memory.second_audit PRIOR TRACE OUT SPEC")
    run(*map(Path, sys.argv[1:]))

"""Independent C121 audit. Sum switch-date likelihoods and reconstruct every hard decision."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

import check_recursive_reuse as r
import check_selector_online as q
from check_patch_logic import load, require
from check_release_selector import ORIGINS

equal = np.testing.assert_array_equal
METHODS = ["Wait", "Retry", "Soft"]
DATES = [17, 68, 124]
EVENTS = [(0, 0)]+[(key, start) for key in range(1, 24) for start in DATES]


def posterior(guesses, feedback):
    """Marginalize all possible previous dates in log space with a prefix likelihood sum."""
    n = len(feedback)
    hits = np.vstack((np.zeros((1, 24)), np.cumsum(guesses == feedback[:, None], axis=0)))
    # All paths share the factor 0.025 per observation. Each agreement multiplies this by 38.
    ll = hits*np.log(38.)
    time = np.arange(n+1)*np.log(191/192)
    old = ll[1:, 0]+time[1:]
    # A date contributes its old-key prefix and all subsequent new-key terms.
    # Subtract the new-key prefix so ll[t,k] can be added once at time t.
    dated = np.log(1/(192*23))+time[:-1, None]+ll[:-1, :1]-ll[:-1, 1:]
    new = np.logaddexp.accumulate(dated, axis=0)+ll[1:, 1:]
    score = np.column_stack((old, new))
    weights = np.exp(score-score.max(1, keepdims=True))
    return np.vstack((np.eye(1, 24), weights/weights.sum(1, keepdims=True)))


def support(guesses, feedback, arm):
    """Re-evaluate whole eligible suffixes rather than relying on the recorded masks."""
    n = len(feedback)
    states = np.ones((n+1, 24), bool)
    selected = np.zeros(n+1, int)
    resets = np.zeros(n, bool)
    consistent = guesses == feedback[:, None]
    first = None
    for event in range(n):
        selected[event+1] = selected[event]
        if first is None:
            if consistent[event, selected[event]]:
                continue
            first = event
        live = consistent[first:event+1].all(0)
        if not live.any():
            resets[event] = True
            if arm == "Wait":
                states[event+1:] = False
                selected[event+1:] = selected[event]
                break
            live = consistent[event]
            if not live.any():
                first = None
                continue
            first = event
        states[event+1] = live
        if live.sum() == 1:
            selected[event+1] = int(live.argmax())
    return states, selected, resets


def verify_trace(record, guesses, feedback, arm):
    gap = 0.
    if arm == "Soft":
        states = posterior(guesses, feedback)
        gap = float(abs(states-record["evidence"]).max())
        require(gap <= 1e-10, "posterior discrepancy")
        r.close(record["evidence"].sum(1), np.ones(len(states)))
        winner = states.argmax(1)
        confident = np.where(states.max(1)>=.99, np.arange(len(states)), 0)
        active = winner[np.maximum.accumulate(confident)]
        failures = np.zeros(len(guesses), bool)
    else:
        states, active, failures = support(guesses, feedback, arm)
        equal(states, record["evidence"])
    equal(active, record["active"])
    equal(failures, record["empty"])
    equal(guesses[np.arange(len(guesses)), active[:-1]], record["prediction"])
    return gap


def fixture(seed, folder, output, compare):
    q.fixture(seed, folder, output, lambda *args: None)
    prior = load(folder/"fixture.npz")
    saved = load(folder/"diagnostic.npz")
    differences = []
    for change in ("same", "change"):
        group = f"{seed} {change}"
        for style in ("clean", "impossible"):
            key = change+"_"+style
            feedback = prior[f"{change}_Wait_labels"].copy()
            if style != "clean":
                feedback[0] = 2
            equal(saved[key+"_labels"], feedback)
            initial = 0
            for arm in METHODS:
                name = key+"_"+arm+"_"
                record = {k: saved[name+k] for k in ("active", "prediction", "empty", "evidence")}
                verify_trace(record, prior["candidates"], feedback, arm)
                trajectory = record["active"]
                part = group+" "+style+" "+arm
                if arm == "Soft":
                    reference = posterior(prior["candidates"], feedback)
                    require(abs(saved[key+"_direct"]-reference).max() <= 1e-10, "fixture history sum")
                    differences.append(abs(saved[key+"_direct"]-record["evidence"]))
                    if change == "change" and style == "impossible":
                        expected = np.ones(24)/(192*23)
                        expected[0] = 191/192
                        compare("impossible prior", str(seed), abs(record["evidence"][1]-expected).max(), 24)
                if arm == "Wait" and style == "clean":
                    compare("C120 choices", group, (trajectory == prior[change+"_Wait_active"]).sum(), 260)
                    compare("C120 forecasts", group,
                            (record["prediction"] == prior[change+"_Wait_prediction"]).sum(), 259)
                if change == "same":
                    compare("unchanged fixture", part, int((trajectory == 0).sum()), 260)
                elif arm == "Wait" and style == "impossible":
                    compare("first empty", str(seed), np.flatnonzero(record["empty"])[0]+1, 259)
                    compare("retained old", str(seed), (trajectory == 0).sum(), 260)
                else:
                    compare("learned fixture", part, sum(a==b for a,b in zip(q.PERM[trajectory[-1]], [1,0,2,3])), 4)
                    score = sum(q.PERM[k][j]==j for k in trajectory for j in (2,3))
                    compare("protected fixture", part, score, 520)
                initial += int(record["prediction"][0] == 1)
            if style == "impossible":
                compare("first forecast before error", group, initial, 3)
    compare("posterior error", str(seed), np.max(differences), 24960)


def inputs(args, spec, seed, key, add, qualification):
    folder = args.out/str(seed)
    upper, router = q.q.old_weights(args, seed)
    source = r.selector(args, spec, key, "Contrast", 512)
    for name, v in source.items():
        equal(router[name], v)
    guessed, truth = q.single(args, seed+100000, key, upper, router, folder, add)
    bank, output = q.full(args, spec, seed+100000, key, upper, router, folder, "held", add)
    if qualification:
        q.overlap(seed+100000, folder, bank, output, add)
        fixture(seed, folder, output, add)
    noise = np.load(folder/"draws.npy")
    reconstructed = []
    for j in range(4):
        rng = np.random.Generator(np.random.PCG64(800000+1000*j+seed))
        reconstructed.append(rng.integers(0, 40, 192))
    equal(noise, reconstructed)
    add("noise draws", str(seed), (noise == reconstructed).sum(), 768)
    changed = np.isin(noise, [0, 1])
    add("start flips", str(seed), sum(changed[:, k:k+24].sum() for k in (16, 67, 123)), 288)
    return guessed, truth, bank, output, noise


def setup(args, spec):
    raw = json.loads((args.out/"evidence.json").read_text())
    require(raw["spec_sha256"] == r.digest(args.spec), "spec")
    checks = {(item["metric"], item["group"]): (item["value"], item["count"]) for item in raw["observations"]}
    total = len(checks)
    require(total == len(raw["observations"]), "duplicate checks")

    def compare(metric, group, value, count):
        equal(checks.pop((metric, group)), (value, count))

    saved = load(args.out/"channel.npz")
    for i, (a,b) in enumerate(((1,2),(2,0),(0,1))):
        row = saved["mixed"][i]
        equal(row[:2], [a,b])
        expected = np.ones(3, int)
        expected[i] = 38
        equal(np.bincount(row, minlength=3), expected)
        compare("channel counts", str(i), len(row), 40)
        compare("identity channel", str(i), (saved["clean"][i] == i).sum(), 40)
    all_masks = []
    for seed, key in ORIGINS.items():
        data = inputs(args, spec, seed, key, compare, True)
        all_masks.append(data[-1])
        print(seed, "visual inputs, fresh outcomes, diagnostic sequences and draws verified")
    noisy = np.concatenate(all_masks) < 2
    compare("early flips", "all", noisy[:, :16].sum(), 256)
    for onset in DATES:
        compare("window flips", str(onset), noisy[:, onset-1:onset+23].sum(), 384)
    require(not checks, "unverified prerequisites")
    return dict(observations=total, agreements=4*158976, candidate_answers=4*3538944,
                held_answers_per_order=4*221184, sampled_answers_per_order=4*6912,
                fixture_trials=4*259*12, fixture_probabilities=4*24960, draws=3072)


def review(row, original, observed, record):
    key, when = row["key"], row["onset"]
    skip = max(0, when-1)
    installed = record["active"]
    after = installed[skip:]
    failures = np.flatnonzero(record["empty"])
    bad = np.flatnonzero(original != record["prediction"])
    recovered = next((k for k in range(len(after)) if (after[k:]==key).all()), None)
    times = np.nonzero(installed[1:] != installed[:-1])[0]
    moves = np.nonzero(np.diff(after))[0]
    first_hit = np.flatnonzero(after[1:] == key)
    loss = np.zeros((len(after), 4), bool)
    for j, v in enumerate(q.PERM[key]):
        if j == v:
            loss[:, j] = q.NAMES[after, j] != v
    pair_errors = None
    if q.MOVED[key] == 2:
        a,b = [j for j in range(4) if q.PERM[key][j] == j]
        pair_errors = sum(int(((q.NAMES[after, i] != i) | (q.NAMES[after, j] != j)).sum()) for i,j in ((a,b),(b,a)))
    summary = dict(active=installed[-1], moved=q.MOVED[key], installed=recovered,
                   first_change=moves[0]+1 if len(moves) else None,
                   first_correct=first_hit[0]+1 if len(first_hit) else None,
                   changes=len(moves), prior_changes=(times<skip).sum(),
                   bad_choices=(after[moves+1]!=key).sum(), departures=(after[moves]==key).sum(),
                   prior_errors=(bad<skip).sum(), total_errors=len(bad),
                   errors48=((bad>=skip) & (bad<skip+48)).sum(), post_errors=(bad>=skip).sum(),
                   flips=(original!=observed).sum(),
                   flips24=(original[skip:skip+24]!=observed[skip:skip+24]).sum(),
                   untouched_by_corner=loss.sum(0).tolist(), untouched_states=loss.any(1).sum(),
                   pair_errors=pair_errors, empties=len(failures), first_empty=failures[0]+1 if len(failures) else None,
                   true_p24=record["evidence"][skip+24,key] if row["arm"]=="Soft" else None)
    for field, value in summary.items():
        require(row[field] == value, "summary "+field)


def verify_tables(summary):
    groups = summary["profiles"]
    qualified, passed = True, True
    for term in ("clean","noisy"):
        masked = [v for v in summary["rows"] if v["condition"] == term]
        for method in METHODS:
            cases = [v for v in masked if v["key"] and v["arm"] == method]
            same = [v for v in masked if not v["key"] and v["arm"] == method]
            eligible = [v for v in cases if v["moved"] != 4]
            delays = [v["installed"] for v in cases if v["active"] == v["key"]]
            counts = dict(histories=len(cases), stable24=sum(t<=24 for t in delays),
                          stable48=sum(t<=48 for t in delays), final_correct=len(delays),
                          protected=sum(not any(v["untouched_by_corner"]) for v in eligible),
                          eligible=len(eligible), stationary=len(same),
                          false_stationary=sum(bool(v["changes"]) for v in same),
                          false_prior=sum(bool(v["prior_changes"]) for v in cases),
                          errors48=sum(v["errors48"] for v in cases), total48=48*len(cases),
                          empty=sum(v["first_empty"] is not None for v in cases),
                          median_delay=float(np.median(delays)) if delays else None)
            require(groups[term][method] == counts, "profile "+method+" "+term)
            if method=="Wait" and term=="clean":
                qualified = (counts["stable24"]==276 and counts["protected"]==168 and
                             not (counts["false_prior"] or counts["false_stationary"]))
            if method=="Soft":
                passed &= counts["protected"]*100>=99*counts["eligible"]
                passed &= not (counts["false_prior"] or counts["false_stationary"])
                for seed in ORIGINS:
                    part = [v for v in cases if v["seed"] == seed]
                    fast = sum((v["installed"] or 0)<=24 and v["installed"] is not None for v in part)
                    passed &= fast*100 >= 95*len(part)
                    if term == "noisy":
                        baseline = [v for v in masked if v["seed"]==seed and v["arm"]=="Wait" and v["key"]]
                        passed &= sum(v["errors48"] for v in part)<sum(v["errors48"] for v in baseline)
    require(summary["qualified"] == qualified, "clean control mismatch")
    require(summary["passed"] == (passed and qualified), "decision discrepancy")


def run(args,spec):
    archive = json.loads((args.out/"summary.json").read_text())
    equal(archive["maps"], q.NAMES)
    equal(archive["arms"], METHODS)
    equal(archive["onsets"], DATES)
    seen = comparisons = 0
    gap = 0.
    for seed,key in ORIGINS.items():
        guesses, targets, bank, output, noise = inputs(args,spec,seed,key,lambda *args:None,False)
        folder = args.out/str(seed)
        recorded = np.load(folder/"feedback.npy")
        traces = {name:load(folder/f"{name}.npz") for name in METHODS}
        cache = {}
        i = 0
        for draw in range(-1,4):
            for desired,date in EVENTS:
                actual = targets[:,0].copy()
                if date:
                    actual[date-1:] = targets[date-1:,desired]
                observed = actual.copy()
                if draw != -1:
                    for num, mapping in enumerate(([1,2,0],[2,0,1])):
                        mask = noise[draw] == num
                        observed[mask] = np.asarray(mapping)[actual[mask]]
                equal(recorded[i], np.stack([actual,observed]))
                for method in METHODS:
                    row = archive["rows"][seen]
                    metadata = [row[k] for k in ("seed","key","onset","draw","arm","condition")]
                    require(metadata==[seed,desired,date,draw,method,"clean" if draw<0 else "noisy"], "order")
                    trace = {k:v[i] for k,v in traces[method].items()}
                    gap = max(gap,verify_trace(trace,guesses,observed,method))
                    review(row,actual,observed,trace)
                    ending = int(trace["active"][-1])
                    if (desired,ending) not in cache:
                        cache[desired,ending] = q.endpoint_accuracy(bank,output,desired,ending)
                    require(row["held"] == cache[desired,ending], "held outcomes")
                    seen += 1
                i += 1
        comparisons += len(cache)
        print(seed, "verified decisions, likelihood sums and held outcomes",len(cache))
    require(seen==4200==len(archive["rows"]), "missing records")
    verify_tables(archive)
    return dict(histories=seen, forecasts=seen*192, states=seen*193, posterior_values=1400*193*24,
                posterior_error=gap, held_combinations=comparisons, final_answers_per_order=comparisons*221184,
                qualified=archive["qualified"],passed=archive["passed"])
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for name in ("spec", "base", "selectors", "reference", "history", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    record = json.loads((args.out/f"{args.stage}.json").read_text())
    require(record["code_sha256"] == r.digest(Path(__file__).with_name("selector_noise.py")), "runner")
    require(record["spec_sha256"] == r.digest(args.spec), "specification")
    require(spec["plan_sha256"] == r.digest(args.spec.with_suffix(".md")), "plan")
    for field, source in (("history", args.history), ("reference", args.reference), ("selectors", args.selectors),
                          ("weights", args.base), ("modules", Path(__file__).parent)):
        for filename, digest in spec[field].items():
            require(r.digest(source/filename) == digest, "changed source "+filename)
    begin = time.process_time()
    audit = setup(args, spec) if args.stage == "setup" else run(args, spec)
    audit.update(cpu_seconds=time.process_time()-begin, verifier=r.digest(Path(__file__)))
    dest = args.out/f"{args.stage}_verified.json"
    if dest.exists():
        old = json.loads(dest.read_text())
        require(all(old[k] == audit[k] for k in audit if k != "cpu_seconds"), "audit changed")
    else:
        dest.write_text(json.dumps(audit, indent=2)+"\n")
    print(audit)

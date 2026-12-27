"""Read the admitted Column 26 and 30 runs. All pairwise arrays put the control first."""
import json
from itertools import product


SHIFT = 1280


def shortcuts(folder, methods):
    summary = json.loads((folder / "summary.json").read_text())
    evidence = json.loads((folder / "evidence.json").read_text())
    # In each archive gate 1 admitted gate 2, which stopped the experiment.
    gates = {name: g["passed"] for name, g in summary["gates"].items()}
    assert gates in ({"original": True, "shortcut": False}, {"ordinary": True, "perfect": False})
    records = iter(zip(summary["runs"], evidence, strict=True))
    trials = iter(summary.get("pairs") or summary["comparisons"])
    admitted = []
    for case, seed, hidden, dose in product(("original", "alias"), (0, 1), (False, True), (0, 18)):
        batch = []
        for method in methods:
            run, log = next(records)
            assert (run["case"], run["seed"], run["hidden"], len(run["flips"]), run["method"]) == (
                case, seed, hidden, dose, method)
            batch.append((run, log))
        trial = next(trials)
        run = batch[-1][0]
        assert run["passed"] and run["costs"]["peak"] <= 8 and run["costs"]["returns"] == 1792
        assert trial["extra"] == run["errors"] - batch[0][0]["errors"] <= 53
        assert trial["passed"] or case == "alias"
        if case == "alias":
            failures = trial.get("failures", [] if trial["passed"] else ["deadline"])
            limit = trial.get("deadline", 32)
            assert (run["recovery"] > limit) == ("deadline" in failures)
            if "pre_switches" in run:
                assert (not hidden and run["pre_switches"] > 0) == ("early" in failures)
            admitted.append((dict(seed=seed, hidden=hidden, flips=dose, failures=failures), batch[-2:]))
    assert next(records, None) is None
    return gates, admitted


def examine(pair):
    """Verify shift leaders, use, true errors and the cue/pair part of stable selection."""
    assert pair[0][1]["scenes"] == pair[1][1]["scenes"]
    result = dict(start=[], first_ab=[], stable=[], tail=[], parents=[])
    for run, log in pair:
        leaders = [calls[0][:2] for calls in log["messages"]]
        assert leaders[SHIFT] == run["at_shift"] == run["checkpoints"][2]["cue"]
        assert leaders.index("AB", SHIFT) + 1 == run["first_ab"]
        assert run["history"]["hits"][SHIFT:].count("0") == run["tail"]
        # Each post-update record begins with the two A/B pairs. The next scene
        # supplies the deployed cue. Complete tables are part of archived stable.
        history = run.get("ab") or run["history"]["ab"]
        assert len(leaders) == 1792 and len(run["checkpoints"]) == len(log["tests"]) == 7
        width = len(history) // len(leaders)
        ab = [history[i:i+4] for i in range(0, len(history), width)]
        target = "..34" if run["hidden"] else "1234"
        last_wrong = max(t for t in range(1, len(leaders))
                         if leaders[t] != "AB" or ab[t-1] != target)
        assert last_wrong + 1 == run["stable"]
        result["start"].append(leaders[SHIFT])
        result["first_ab"].append(run["first_ab"] - SHIFT)
        result["stable"].append(run["stable"] - SHIFT)
        result["tail"].append(run["tail"])
        result["parents"].append(ab[SHIFT-1])
    return result


def duels(folder):
    rows = []
    gates, admitted = shortcuts(folder, ("votes", "duel"))
    for row, pair in admitted:
        row.update(examine(pair))
        (votes, _), (duel, log) = pair
        faster = row["start"] == ["EF", "EF"] and duel["stable"] < votes["stable"]
        if faster:
            last_ef = max(t for t, calls in enumerate(log["messages"], 1)
                          if any(call.startswith("EF") for call in calls))
            assert last_ef == duel["retired"]
            row["gap"] = duel["retired"] - duel["stable"]
            row["same_tables"] = ([p["table"] for p in votes["parents"]] ==
                                  [p["table"] for p in duel["parents"]])
            row["earlier_same_parents"] = (row["parents"][0] == row["parents"][1]
                                           and duel["first_ab"] < votes["first_ab"])
        rows.append(row)
    return dict(gates=gates, order=["votes", "duel"], perfect=rows)


def divergence(pair):
    (reserve, left), (full, right) = pair
    t = next(i for i, (a, b) in enumerate(zip(left["messages"], right["messages"], strict=True), 1)
             if a != b)
    # First different query coincides here with a change of the answering pair.
    selected = [log["messages"][t-1][0][:5] for _, log in pair]
    assert reserve["selected"][:5*(t-1)] == full["selected"][:5*(t-1)]
    assert selected[0] != selected[1]
    kept = selected[1]
    events = right["ledger"][kept]
    n = next(i for i, event in enumerate(events) if event[3] > 0)
    conflict = events[n][0]
    true = kept == "AB134" or (not full["hidden"] and kept == "AB012")
    assert full["first"][kept] == [conflict, n, int(true)]
    assert conflict < t and n < 16
    balances = [log["ledger"][kept][n][2] for _, log in pair]
    assert balances == [n-16, 0]
    return dict(scene=t, selected=selected, conflict=conflict, prior=n, true=true, balances=balances)


def protection(folder):
    rows, totals = [], {}
    gates, admitted = shortcuts(folder, ("votes", "reserve", "full"))
    for row, pair in admitted:
        row.update(examine(pair))
        matched = row["start"] == ["EF", "EF"]
        group = "visible_matched" if matched and not row["hidden"] else "remaining"
        subtotal = totals.setdefault(str(row["flips"]), {}).setdefault(group, [0, 0])
        for i, errors in enumerate(row["tail"]):
            subtotal[i] += errors
        if matched:
            row["first"] = divergence(pair)
            # The exhaustive test scores the deployed E/F, never A/B in these runs.
            tests = [log["tests"][2] for _, log in pair]
            probes = [run["checkpoints"][2] for run, _ in pair]
            assert tests[0] == tests[1] and probes[0]["hits"] == probes[1]["hits"]
            assert all(p["step"] == SHIFT for p in probes)
            row["both_ef_hits_of"] = [sum(probes[0]["hits"]), sum(map(len, tests[0]))]
        rows.append(row)
    return dict(gates=gates, order=["reserve", "full"], perfect=rows, tail_by_flips=totals)


def analyze(root):
    return {"C26": duels(root / "C26"), "C30": protection(root / "C30")}

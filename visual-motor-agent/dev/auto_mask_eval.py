"""Task 00215. Evaluate locked choices, hidden switches and matched forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np

import auto_mask as A
import auto_mask_forecast as P


def delay(correct, width):
    """First observation starting a correct streak, one-based, length+1 if absent."""
    groups = np.lib.stride_tricks.sliding_window_view(correct, width, axis=1).all(axis=2)
    return np.where(groups.any(1), groups.argmax(1) + 1, correct.shape[1] + 1)


def blocks(trace, route):
    """Group actual switches by destination. Initial visits have no switch."""
    visits = trace.reshape(len(trace), -1, A.VISIT)
    e, j = np.indices(visits.shape[:2])
    take = (j > 0) & ((e + j) % 2 == route)
    return visits[take] == route, visits[e[take], j[take]-1, -1] == 1-route


def switch_row(seed, domain, choices):
    pieces = [blocks(choice, A.ROUTES.index(domain)) for choice in choices]
    correct, before = [np.concatenate(items) for items in zip(*pieces)]
    first, streak = [delay(correct, w) for w in (1, 8)]
    settled = correct[:, A.WIDTH-1:]
    def stats(x):
        return dict(p50=int(np.percentile(x, 50, method="inverted_cdf")),
                    p95=int(np.percentile(x, 95, method="inverted_cdf")),
                    failed=int((x > A.VISIT).sum()))
    return dict(seed=seed, domain=domain, n=len(streak), pre_correct=int(before.sum()),
                correct=int(correct.sum()), total=correct.size,
                correct_by_observation=correct.sum(0).tolist(),
                settled_correct=int(settled.sum()), settled_total=settled.size,
                first=stats(first), streak=stats(streak),
                by8=int((streak <= 8).sum()), by16=int((streak <= 16).sum()),
                by32=int((streak <= 32).sum()),
                reversals=int((correct[:, :-1] & ~correct[:, 1:]).sum()),
                wrong_after_streak=int(((np.arange(1, A.VISIT+1) >= streak[:, None]+8)
                                        & ~correct).sum()))


def total_row(seed, name, choice, error):
    valid = choice >= 0
    e, t = np.indices(choice.shape)
    correct = choice == (e + t // A.VISIT) % 2
    initial = valid & (t < A.VISIT)
    return dict(seed=seed, name=name, correct=int(correct.sum()), total=int(valid.sum()),
                ties=int((valid & (error[:, :, 0] == error[:, :, 1])).sum()),
                initial_correct=int(correct[initial].sum()), initial_total=int(initial.sum()),
                startup=int((~valid).sum()))


def criteria(switches, forecasts):
    """Use exact counts for the 99%, 95% and three percentage point thresholds."""
    margins = []
    for (seed, name, domain, offset), rows in forecasts.items():
        if offset != A.ANCHOR:
            continue
        field = A.E.KINDS[domain][0]
        ref, auto = rows[domain], rows["auto"]
        np.testing.assert_array_equal(ref["n"], auto["n"])
        n = int(ref["n"][1])
        if n <= 0:
            raise ValueError("No eligible primary targets")
        lost = round(n * ref[field][1]) - round(n * auto[field][1])
        margins.append(100*lost <= 3*n)
    if not switches or not margins:
        raise ValueError("Missing scores")
    return dict(settled=all(100*r["settled_correct"] >= 99*r["settled_total"] for r in switches),
                delay=all(100*r["by16"] >= 95*r["n"] for r in switches),
                forecast=all(margins))


def summarize(out, previous, mixed):
    switches, totals, forecasts, rows = [], [], {}, []
    for seed in A.F.FIRST:
        choices = []
        for name in A.E.EXAMS:
            choice, error = A.read(out, mixed, seed, name)
            choices.append(choice)
            totals.append(total_row(seed, name, choice, error))
            for domain in A.ROUTES:
                for offset in A.OFFSETS:
                    values = P.readings(out, previous, mixed, seed, name, domain, offset)
                    forecasts[seed, name, domain, offset] = values
                    for arm, metrics in values.items():
                        data = {k: [v if np.isfinite(v) else None for v in np.asarray(series).tolist()]
                                for k, series in metrics.items()}
                        rows.append(dict(seed=seed, name=name, domain=domain, offset=offset,
                                         arm=arm, **data))
        for d in A.ROUTES:
            switches.append(switch_row(seed, d, choices))
    rules = criteria(switches, forecasts)
    result = dict(criteria=rules, switches=switches, totals=totals, forecasts=rows)
    (out / "decisions.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(rules)
    for r in switches:
        print({k: v for k, v in r.items() if k != "correct_by_observation"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "mixed"):
        parser.add_argument("--" + arg, type=Path, required=True)
    summarize(**vars(parser.parse_args()))

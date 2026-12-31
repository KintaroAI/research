"""Each unit has two four-way interventions. Resample units, never rows."""
import math
import numpy as np


def wilson(wins, n):
    p, z = wins/n, 1.95996398454
    mid = p+z*z/(2*n)
    d = z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [(mid+x)/(1+z*z/n) for x in (-d, d)]


def hits(records, arm):
    values = []
    for i, r in enumerate(records):
        if (r["scene"], r["q"], r["a"], r["b"]) != (i//8, i//4%2, i//2%2, i%2):
            raise ValueError("incomplete group")
        x, y = r["arms"][arm]["logits"]
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("nonfinite score")
        values.append((x, y)[r["gold"]] > (x, y)[1-r["gold"]])
    return np.array(values).reshape(-1, 2, 2, 2)


def scores(records, arm):
    ok = hits(records, arm)
    n, wins = len(ok), int(ok.all((1, 2, 3)).sum())
    out = [r["arms"][arm] for r in records]
    return dict(rows=int(ok.sum()), groups=wins, n=n,
                quarters=int(ok.all((2, 3)).sum()), interval=wilson(wins, n),
                both_a=int(ok.all(2).sum()), both_b=int(ok.all(3).sum()),
                unrestricted=sum(x["top"] == r["names"][r["gold"]] for x,r in zip(out,records)),
                positions=float(np.mean([x["positions"] for x in out])))


def delta(records, arm, base):
    diff = (hits(records, arm).all((1,2,3)).astype(float)
            - hits(records, base).all((1,2,3)).astype(float))
    draws = np.random.default_rng(5900).choice(diff, (5000, len(diff))).mean(1)
    return [float(diff.mean()), *np.quantile(draws, (.025, .975)).tolist()]


def fixtures(rows):
    def feed(arm, result):
        for r in rows:
            choice = result(r)
            r.setdefault("arms", {})[arm] = dict(logits=[float(choice == i) for i in range(2)],
                                                top="", positions=1)
        return scores(rows, arm)
    assert feed("yes", lambda r: r["gold"])["groups"] == len(rows)//8
    assert feed("no", lambda r: 1-r["gold"])["rows"] == 0
    assert feed("ties", lambda r: -1)["rows"] == 0
    for k in ("a", "b"):
        s = feed(k, lambda r: r[k]^r["q"])
        assert s["groups"] == 0 and s["rows"] == len(rows)//2
    return 5

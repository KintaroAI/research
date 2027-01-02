"""F635. Ownership decisions and reversal limits for stored event codes."""
import numpy as np

from .audit import require
from .graph_score import paired
from .read_cases import grammar
from .read_scores import measures, values


def _decision(row, arm):
    pred = row["pred"][arm]
    (i, j), (a, b) = row["top"][arm]
    require(i != j and min(i, j) >= 0 and np.isfinite([a, b]).all()
            and a >= b and (pred is None) == (a == b), (arm, "top two or tie"))
    return pred, i, j, a, b


def collisions(rows, payload, arm=None):
    """Bound complete panels using same-verb actor reversals only.

    Count each address pair once, even when its panel occurs in both orders.
    With predictions, check the same payload and suffix give identical output.
    """
    require(payload and len(rows) and len(rows) % 8 == 0, "incomplete panel")
    n = len(next(iter(payload.values())))
    require(all(len(a) == n and a.dtype.kind in "iuf" for a in payload.values()), "code rows")
    codes = [b"".join(a[i].tobytes() for a in payload.values()) for i in range(n)]
    addresses = np.array([r["address"]["Text"] for r in rows]).reshape(-1, 2, 2, 2)
    require(np.array_equal(np.unique(addresses), np.arange(n)) and
            np.array_equal(addresses[..., 0], addresses[..., 1]), "event coverage")
    seen = {}
    for i, r in enumerate(rows):
        swap = rows[i ^ 4]
        require(r["suffix"] == swap["suffix"] and r["gold"] != swap["gold"], "actor reversal")
        if arm is not None:
            key = codes[r["address"]["Text"]], r["suffix"]
            answer = _decision(r, arm)
            require(seen.setdefault(key, answer) == answer, (arm, "same prompt changed output"))

    # Each panel crosses actor order, verb, and time. One collided verb
    # makes the panel impossible even if the other verb is recoverable.
    pairs, possible = set(), []
    for events in addresses[..., 0]:
        panel = [tuple(sorted(pair)) for pair in events.T]
        pairs.update(panel)
        if all(codes[i] != codes[j] for i, j in panel):
            possible.append(tuple(sorted(panel)))
    require(2*len(pairs) == n and all(i != j for i, j in pairs), "reversal matching")
    return dict(distinct_codes=len(set(codes)), reversal_pairs=len(pairs),
                collisions=sum(codes[i] == codes[j] for i, j in pairs),
                panel_ceiling=len(possible), distinct_ceiling=len(set(possible)))


def compare(rows, arms, reference="Raw"):
    """Retain the same successful Raw panels. Bootstrap whole unordered name pairs."""
    require(len(rows) == 1024, "F627 owner schedule")
    groups = [" ".join(sorted(grammar(r["event"]))) for r in rows[::8]]
    keys = [sorted(r["event"] for r in rows[i:i+8:2]) for i in range(0, len(rows), 8)]
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    require(len(set(groups)) == 24 and len(first) == 96, "F627 panel support")
    _, base = values(rows, "owner", reference)
    require(base.sum() == 118 and np.array_equal(base[first][inverse], base), "raw panels")
    sample = paired([dict(article=g) for g in groups], range(len(groups)), seed=635)

    def interval(delta, mask=None):
        result = sample(delta, mask)
        result["clusters"] = result.pop("articles")
        return result

    metrics = {}
    for arm in arms:
        hit, ok = values(rows, "owner", arm)
        require(np.array_equal(ok[first][inverse], ok), (arm, "inconsistent repeated panels"))
        kept, gained, lost = ok & base, ok & ~base, ~ok & base
        score = measures(rows, "owner", arm)
        score.update(role_pairs=int(hit.reshape(-1, 2).all(1).sum()),
                     retained=int(kept.sum()), gained=int(gained.sum()), lost=int(lost.sum()),
                     distinct_retained=int(kept[first].sum()), distinct_gained=int(gained[first].sum()),
                     distinct_lost=int(lost[first].sum()), passed=bool(kept.sum() >= 107),
                     retention=interval(ok, base), delta=interval(ok.astype(int)-base))
        metrics[arm] = score
    return metrics

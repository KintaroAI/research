"""CPU scoring for paired transfer events. Never call a model or inspect a checkpoint."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import re

import numpy as np


FRAMES = (("gave", "to"), ("got", "from"), ("handed", "to"), ("received", "from"))
PEOPLE = "Tom Sam Tim Max Ben Jack Lily Emma Lucy Anna Sue Jane".split()
OBJECTS = "ball book cup box toy hat bag pen".split()
PILOT_PEOPLE = "Bob Amy Mia Timmy Sally John Mary Sarah".split()
PILOT_OBJECTS = ["doll", "kite"]
# Innermost dimension is direction, so we can check both flips together.
Q, R, D = np.array([(q, r, d) for q, r, d in product(range(4), range(4), range(2))
                    if q // 2 != r // 2]).T
STRATA = dict(all=np.ones(len(Q), bool), same_order=Q % 2 == R % 2, opposite_order=Q % 2 != R % 2)
TOL = 1e-9


@dataclass
class Panel:
    ids: np.ndarray                # [group, template, reversal, token]
    truth: np.ndarray              # independently generated [group, template, reversal, role]
    words: dict                    # single-token literal -> ID
    pieces: tuple                  # ID -> bytes
    groups: list                   # (person, person, object)
    audit: dict

    def text(self, ids):
        def piece(i):
            return self.pieces[i] if 0 <= i < len(self.pieces) else f"<ID {i}>".encode()
        return b"".join(piece(i) for i in ids).decode("utf8", errors="replace")


def _find_seen(cache, inputs, chunk=8 << 20):
    # Case-folded complete clauses with literal spaces and terminal dot.
    # Lookahead includes overlapping occurrences. Candidates are shorter than 128 bytes.
    pattern = re.compile(rb"then (?=([a-z]+ (?:gave|handed|got|received) the [a-z]+ (?:to|from) [a-z]+\.))")
    hits, hashes = {}, {}
    for split in ("train", "validation", "report"):
        seen, h, count, tail = set(), sha256(), 0, b""
        with (Path(cache) / (split + ".bin")).open("rb") as f:
            while raw := f.read(chunk):
                h.update(raw)
                count += len(raw)
                block = tail + raw.lower()
                seen.update(b"then " + match for match in pattern.findall(block))
                tail = block[-128:]
        hashes[split] = h.hexdigest()
        if hashes[split] != inputs[split]["sha"] or count != inputs[split]["nbytes"]:
            raise ValueError("Open split mismatch " + split)
        hits[split] = seen
    return hits, hashes


def _assemble(name, groups, encode, pieces, hits, hashes):
    people, objects = ((PILOT_PEOPLE, PILOT_OBJECTS) if name == "pilot" else (PEOPLE, OBJECTS))
    by_bytes = {piece: i for i, piece in enumerate(pieces)}
    bank = ["Then", "the", *people, *objects, *(w for frame in FRAMES for w in frame)]
    words = {w: by_bytes[(" " + w).encode()] for w in bank}
    words["."] = by_bytes[b"."]
    kept, rows, labels = [], [], []
    excluded = {split: 0 for split in hits}
    for a, b, obj in groups:
        row, label, strings = [], [], set()
        for f, (verb, prep) in enumerate(FRAMES):
            for donor, receiver in ((a, b), (b, a)):
                first, last = (donor, receiver) if f % 2 == 0 else (receiver, donor)
                sentence = f" Then {first} {verb} the {obj} {prep} {last}."
                expected = [words[w] for w in ("Then", first, verb, "the", obj, prep, last, ".")]
                if len(sentence) >= 128 or list(encode(sentence)) != expected:
                    raise ValueError("Tokenization mismatch " + sentence)
                strings.add(sentence.strip().lower().encode())
                row.append(expected)
                label.append([words[donor], words[obj], words[receiver]])
        if len(strings) != 8:
            raise ValueError("The eight clauses must differ")
        drops = [s for s, seen in hits.items() if strings & seen]
        if drops:
            for s in drops:
                excluded[s] += 1
            continue
        kept.append((a, b, obj))
        rows.append(row)
        labels.append(label)
    pairs = len({(a, b) for a, b, _ in kept})
    if ((name == "pilot" and len(kept) != 8) or
            (name == "report" and (len(kept) < 256 or pairs < 32 or len({x[2] for x in kept}) != 8))):
        raise ValueError("Too few surviving event groups")
    ids = np.array(rows, dtype="<i8").reshape(-1, 4, 2, 8)
    truth = np.array(labels, dtype="<i8").reshape(-1, 4, 2, 3)
    audit = dict(name=name, groups=len(kept), pairs=pairs, strings=len(kept)*8,
                 comparisons=len(kept)*16, dropped=len(groups)-len(kept), excluded_by_split=excluded,
                 hashes=hashes, ids_sha=sha256(ids.tobytes()).hexdigest())
    return Panel(ids, truth, words, pieces, kept, audit)


def build(corpus, cache):
    """Bind to F257's tokenizer and the three F146 open streams."""
    from tokenizers import Tokenizer

    corpus = Path(corpus)
    setup = json.loads((corpus / "setup.json").read_text())
    artifacts = {}
    for f in ("pieces.json", "tokenizer.json"):
        artifacts[f] = sha256((corpus / f).read_bytes()).hexdigest()
        if artifacts[f] != setup["artifacts"][f]:
            raise ValueError("Tokenizer hash mismatch " + f)
    pieces = tuple(bytes.fromhex(w) for w in json.loads((corpus / "pieces.json").read_text()))
    tokenizer = Tokenizer.from_file(str(corpus / "tokenizer.json"))
    hits, hashes = _find_seen(cache, setup["inputs"])
    def make(name, pairs, objects):
        groups = [(a, b, o) for a, b in pairs for o in objects]
        return _assemble(name, groups, lambda s: tokenizer.encode(s, add_special_tokens=False).ids,
                         pieces, hits, {**hashes, **artifacts})
    return {"pilot": make("pilot", zip(PILOT_PEOPLE[::2], PILOT_PEOPLE[1::2]), PILOT_OBJECTS),
            "report": make("report", combinations(PEOPLE, 2), OBJECTS)}


def _mean(a):
    return float(np.mean(a, dtype=np.float64))


def _read(panel, decoded):
    """Parse only the emitted IDs. Surface matches remain diagnostics even if syntax fails."""
    w = panel.words
    then, first, verb, the, obj, prep, last, dot = np.moveaxis(decoded, -1, 0)
    people = [w[x] for x in PEOPLE + PILOT_PEOPLE if x in w]
    objects = [w[x] for x in OBJECTS + PILOT_OBJECTS if x in w]
    orient = np.full(first.shape, -1, np.int8)
    for f, (v, p) in enumerate(FRAMES):
        orient[(verb == w[v]) & (prep == w[p])] = f % 2
    names = np.isin(first, people) & np.isin(last, people) & (first != last)
    valid = ((then == w["Then"]) & (the == w["the"]) & (dot == w["."]) &
             (orient >= 0) & names & np.isin(obj, objects))
    parsed = np.stack((np.where(orient == 0, first, last), obj,
                       np.where(orient == 0, last, first)), axis=-1).astype(np.int64)
    parsed[~valid] = -1
    same = parsed == panel.truth
    exact = panel.ids == decoded
    swapped_names = (parsed[..., [0, 2]] == panel.truth[..., [2, 0]]).all(axis=-1)
    invented = valid & ~swapped_names & ~same[..., [0, 2]].all(axis=-1)
    metrics = dict(
        token=_mean(exact), exact_span=_mean(exact.all(axis=-1)), event=_mean(same.all(axis=-1)),
        valid=_mean(valid), invalid_count=int((~valid).sum()),
        out_of_vocab_count=int(((decoded < 0) | (decoded >= len(panel.pieces))).any(axis=-1).sum()),
        donor=_mean(same[..., 0]), object=_mean(same[..., 1]), recipient=_mean(same[..., 2]),
        reversed_event=_mean(swapped_names & same[..., 1]), other_actor=_mean(invented),
        wrong_object=_mean(valid & ~same[..., 1]), partial_event=_mean(same.any(-1) & ~same.all(-1)),
        first_position=_mean(exact[..., 1]), object_position=_mean(exact[..., 4]),
        second_position=_mean(exact[..., 6]),
        both_directions=_mean(same.all(axis=(-1,-2))),
        event_by_frame=[_mean(same[:, f].all(-1)) for f in range(4)])
    return parsed, metrics


def _cos(a, b):
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.divide((a * b).sum(axis=-1), denom, out=np.full_like(denom, np.nan), where=denom != 0)


def _compare(margin):
    return np.where(margin > TOL, 1, np.where(margin < -TOL, -1, 0))


def _geometry(delta):
    # delta = 0 on tied comparisons, +/-1 on strict wins and strict losses.
    out = {}
    for key, use in STRATA.items():
        d = delta[:, use]
        out[key] = dict(strict=_mean(d == 1), half_credit=(1+_mean(d))/2, tied=_mean(d == 0),
                        both_directions=_mean((d.reshape(-1, 2) == 1).all(axis=-1)))
    return out


def lexical(panel):
    """Aligned lexical matching and an order-blind control. Neither sees labels."""
    ids = panel.ids
    bag = np.sort(ids, axis=-1)
    def margin(x):
        return ((x[:, Q, D] == x[:, R, D]).sum(axis=-1) -
                (x[:, Q, D] == x[:, R, 1-D]).sum(axis=-1))
    if not np.array_equal(bag[:, :, 0], bag[:, :, 1]):
        raise ValueError("Different token bags across directions")
    return dict(bag=_geometry(_compare(margin(bag))), aligned=_geometry(_compare(margin(ids))))


def _confidence(panel, metrics, draws, seed):
    # One row per group. A resampled pair brings all its surviving objects along.
    pairs = np.array([g[:2] for g in panel.groups])
    unique, idx = np.unique(pairs, axis=0, return_inverse=True)
    sums = np.zeros((len(unique), metrics.shape[1]))
    np.add.at(sums, idx, metrics)
    rng = np.random.default_rng(seed)
    n = len(unique)
    boot = rng.multinomial(n, np.full(n, 1/n), size=draws)
    means = (boot @ sums) / (boot @ np.bincount(idx))[:, None]
    endpoints = np.quantile(means, [.025, .975], axis=0).T
    omitted = np.stack([metrics[(pairs != actor).all(axis=1)].mean(axis=0) for actor in np.unique(pairs)])
    return [dict(estimate=float(col.mean()), ci95=ci.tolist(),
                 leave_actor_range=[float(loo.min()), float(loo.max())])
            for col, ci, loo in zip(metrics.T, endpoints, omitted.T)]


def _examples(panel, decoded, pos, neg, wins, recovered):
    rows = []
    def value(x):
        return float(x) if np.isfinite(x) else None
    def add(g, j, kind):
        q, r, d = Q[j], R[j], D[j]
        def show(t, z):
            return {"input": panel.text(panel.ids[g, t, z]), "decoded": panel.text(decoded[g, t, z])}
        rows.append(dict(kind=kind, group=int(g), comparison=int(j), query=show(q, d),
                         paraphrase=show(r, d), reversed=show(r, 1-d),
                         similarity=[value(pos[g, j]), value(neg[g, j])],
                         chosen={1:"paraphrase", -1:"reversed", 0:"tie"}[wins[g, j]]))
    for k, g in enumerate(np.linspace(0, len(panel.groups)-1, 4, dtype=int)):
        add(g, [0, 7, 10, 13][k], "fixed")
    for kind, match in [("wrong_geometry", wins < 0), ("correct_but_unreadable", (wins > 0) & ~recovered),
                        ("recovered", (wins > 0) & recovered), ("tie", wins == 0)]:
        if np.any(match):
            add(*np.argwhere(match)[0], kind)
    return rows


def _usage(x):
    flattened = x.reshape(-1, x.shape[-1])
    _, counts = np.unique(flattened, axis=0, return_counts=True)
    p = counts / counts.sum()
    return dict(unique=len(p), largest_share=float(p.max()),
                effective=float(np.exp(-(p*np.log(p)).sum())),
                reversal_collision=_mean((x[:, :, 0] == x[:, :, 1]).all(axis=-1)))


def score(panel, summaries, decoded, *, center=None, codes=None, draws=5000, seed=260):
    """Return JSON-ready metrics. Provide only transmitted slot vectors and free decodes.

    Shapes are [G,4,2,2,D] for summaries, [G,4,2,8] for decoded integer IDs,
    [2,D] for the optional validation means, [G,4,2,2] for optional code IDs.
    D may vary between arms. Never use unquantized vectors for a hard-code arm.
    """
    decoded = np.asarray(decoded)
    if decoded.shape != panel.ids.shape or decoded.dtype.kind not in "iu":
        raise ValueError("Expected integer rollout IDs with panel shape")
    x = np.asarray(summaries, dtype=np.float64)
    shape = panel.ids.shape[:-1]
    if (x.ndim != 5 or x.shape[:-1] != shape + (2,) or not x.shape[-1] or
            not np.isfinite(x).all() or draws < 1):
        raise ValueError("Invalid summary shape, nonfinite data or invalid resample count")
    parsed, direct = _read(panel, decoded)
    latent = x.reshape(*shape, -1)
    out = dict(panel=panel.audit, direct=direct, lexical=lexical(panel), usage=_usage(latent),
               primary="centered" if center is not None else "raw", draws=draws, seed=seed)
    diff = latent[:, :, 0] - latent[:, :, 1]
    out["role_contrast"] = _geometry(_compare(_cos(diff[:, Q], diff[:, R])))
    if codes is not None:
        ids = np.asarray(codes)
        if ids.shape != shape + (2,) or ids.dtype.kind not in "iu" or np.any(ids < 0):
            raise ValueError("Expected a pair of nonnegative code IDs")
        out["code_usage"] = _usage(ids)
        out["code_by_slot"] = [_usage(ids[..., i:i+1]) for i in range(2)]
        shared = (ids[:, Q, D] == ids[:, R, D]).sum(axis=-1)
        reversed_shared = (ids[:, Q, D] == ids[:, R, 1-D]).sum(axis=-1)
        out["hamming"] = _geometry(_compare(shared - reversed_shared))

    def cosines(z):
        return _cos(z[:, Q, D], z[:, R, D]), _cos(z[:, Q, D], z[:, R, 1-D])
    pos, neg = cosines(latent)
    out["raw"] = _geometry(_compare(pos-neg))
    if center is not None:
        center = np.asarray(center, dtype=np.float64)
        if center.shape != x.shape[-2:] or not np.isfinite(center).all():
            raise ValueError("Expected finite validation means [2,D]")
        pos, neg = cosines(latent - center.reshape(-1))
        out["centered"] = _geometry(_compare(pos-neg))
    wins = _compare(pos-neg)
    source = panel.truth[:, Q, D]
    # Independent reference. Never measure agreement with the query's decoded guess.
    hit = (parsed[:, R, D] == source).all(axis=-1)
    false_hit = (parsed[:, R, 1-D] == source).all(axis=-1)
    both = hit & (parsed[:, R, 1-D] == panel.truth[:, Q, 1-D]).all(axis=-1)
    nearer = ((wins > 0) & hit) | ((wins < 0) & false_hit)
    farther = ((wins < 0) & hit) | ((wins > 0) & false_hit)
    retrieved = (wins > 0) & hit
    margin = nearer.astype(np.int8) - farther.astype(np.int8)
    out["retrieval"] = {}
    for key, use in STRATA.items():
        d = wins[:, use]
        both_mask = both[:, use]
        columns = np.column_stack(((d.mean(axis=1) + 1)/2, retrieved[:, use].mean(axis=1),
                                   margin[:, use].mean(axis=1)))
        half, joint, gap = _confidence(panel, columns, draws, seed)
        out["retrieval"][key] = dict(comparisons=d.size, half_credit=half, joint=joint,
            near_minus_far=gap, near_match=_mean(nearer[:, use]), far_match=_mean(farther[:, use]),
            both_unpacked=_mean(both_mask), strict_if_both=_mean(d[both_mask] > 0) if both_mask.any() else None)
    out["examples"] = _examples(panel, decoded, pos, neg, wins, hit)
    return out


def qualify(panel):
    """Fail closed before real scores. The caller also needs to test the actual decoder in isolation."""
    oracle_read = _read(panel, panel.ids)[1]
    swapped_read = _read(panel, panel.ids[:, :, ::-1])[1]
    broken = panel.ids.copy()
    broken[..., 6] = broken[..., 1]
    broken_read = _read(panel, broken)[1]
    controls = lexical(panel)
    # The two slots hold one-hot donor and recipient IDs. Object is held fixed in comparisons.
    actors, inverse = np.unique(panel.truth[..., [0, 2]], return_inverse=True)
    oracle = np.eye(len(actors))[inverse.reshape(panel.ids.shape[:-1] + (2,))]
    result = score(panel, oracle, panel.ids, draws=8)
    constant = score(panel, np.ones_like(oracle), panel.ids, draws=8)
    checks = dict(
        true_tokens=oracle_read["event"] == 1, swapped=swapped_read["reversed_event"] == 1,
        malformed=broken_read["valid"] == 0, lexical_ties=controls["bag"]["all"]["tied"] == 1,
        order_copy=controls["aligned"]["same_order"]["strict"] == 1 and
                   controls["aligned"]["opposite_order"]["half_credit"] == 0 and
                   controls["aligned"]["all"]["strict"] == .5,
        semantic_oracle=result["retrieval"]["all"]["joint"]["estimate"] == 1 and
                        result["retrieval"]["all"]["near_minus_far"]["estimate"] == 1,
        collapse=constant["raw"]["all"]["tied"] == 1 and
                 constant["retrieval"]["all"]["near_minus_far"]["estimate"] == 0)
    if not all(checks.values()):
        raise ValueError(f"Event setup failure {checks}")
    return checks

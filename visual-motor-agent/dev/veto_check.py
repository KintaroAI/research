"""Task 00335. Verify every admission, refusal, write and open forecast."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
from itertools import islice
import json
from pathlib import Path
import threading

import numpy as np
import torch

import absence_check as A
import competition_check as C
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as B
import packed_check as P
import selective_check as L
import spread_check as S
import transition_check as T
import vectors_check as V
import writer_check as W


SAVES, SNAPSHOTS = C.SAVES, C.SNAPSHOTS
REFUSE = 255
WORLDS = (*S.WORLDS, "Breakout")
FORCED = ("First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth")
# SHA256 of the already audited array files in vm319 and vm309.
COURT = dict(frames="cc1bd9c3eecf316b6ed83df5b35441ac919d63af6fa5c35cd998cc797a44d7ea",
             clips="bba7a5ccb9dcec31c93c460065e4ff4c25aba295f3159651f483bd4c4d98242a",
             loss="a968a04c90d3ada1aa846ee3e8cd3ecfe8caf10bfb301f1e0182ff4d5e9a16db")
PRIOR = dict(clips="88d1622f5ff90d1d617ccef296eb363ea0a8993de3520f988017026f1fc570c3",
             loss="67375ab2fd2541e3ee0baaee18aede6a08966b850ab74fa38858731a222b3bf4")
EXTRA = "a59405707c46dc04ec524590e98183327791a5e8cd3506e20521583037e722a1"


def arrays(folder, digests):
    result = {}
    for name, value in digests.items():
        path = folder/f"{name}.npy"
        require(A.digest(path) == value, f"Unexpected {name} source")
        result[name] = np.load(path, mmap_mode="r")
    return result


def resume(start, ids):
    folder = start/"Steady"
    saved = E.archived(folder/"240000.npz", C.STATE)
    np.testing.assert_array_equal(saved["indices"], ids, strict=True)
    old = E.archived(folder/"selection.npz", C.SELECTION)
    initial = saved["values"], saved["moments"], saved["steps"]
    return initial, old


def admit(key, flag, sums, counts, high, previous):
    eligible = (counts > 0) & ((2*high > counts) == flag)
    if not eligible.any():
        return REFUSE, -1.
    scores = np.full(len(counts), -np.inf)
    scores[eligible] = (sums[eligible] @ key)/np.linalg.norm(sums[eligible], axis=1)
    slot = int(scores.argmax())
    best = scores[slot]
    if best < .5:
        return REFUSE, best
    if previous != REFUSE and best-scores[previous] <= .05:
        slot = previous
    return slot, best


def route(keys, flags, old, ticks=SAVES):
    sums, counts, high = (old[k][-1].copy() for k in ("sums", "counts", "high"))
    require(ticks[0] == 0 and ticks[-1] == len(flags), "Incomplete proposal schedule")
    previous = int(old["chosen"][-1])
    snapshots = [(sums.copy(), counts.copy(), high.copy())]
    choices = np.empty(len(flags), np.uint8)
    score = np.empty(len(flags), float)
    for i, (key, flag) in enumerate(zip(keys, flags, strict=True)):
        slot, score[i] = admit(key, flag, sums, counts, high, previous)
        previous = choices[i] = slot
        if slot != REFUSE:
            sums[slot] += key
            counts[slot] += 1
            high[slot] += flag
        if i+1 in ticks:
            snapshots.append((sums.copy(), counts.copy(), high.copy()))
    sums, counts, high = map(np.stack, zip(*snapshots, strict=True))
    return dict(ticks=np.array(ticks, np.int64), chosen=choices, similarity=score, sums=sums,
                counts=counts, high=high)


def writes(history, choices, n):
    """One decision per completed window. A refusal also ends any previous streak."""
    require(len(history) >= 31 and choices.dtype == np.uint8 and
            ((choices < n) | (choices == REFUSE)).all(), "Wrong proposed writers")
    recent = np.lib.stride_tricks.sliding_window_view(np.r_[history[-31:], choices], 32)
    allowed = (recent == choices[:, None]).all(1) & (choices != REFUSE)
    return np.where(allowed, choices, n).astype(np.uint8)


def diagnostic_counts(labels, accepted):
    windows = np.lib.stride_tricks.sliding_window_view(labels, 32)
    require(accepted.shape == (len(windows),), "Missing known windows")
    pure = (windows == windows[:, :1]).all(1)
    result = {}
    for j, w in enumerate(("D", "Discs", "A")):
        selected = pure & (windows[:, 0] == j)
        n, k = int(selected.sum()), int(accepted[selected].sum())
        require(n > 0, "Missing known world")
        result[w] = dict(total=n, accepted=k, pct=100*k/n, passed=10*k >= 9*n)
    return result


def diagnostic(out, prior, old, threshold):
    data = arrays(prior, PRIOR)
    labels = E.archived(prior/"stream.npz", L.STREAM)["labels"]
    flags = data["loss"][:-31].sum(1) > threshold
    # There is no circular wrap. The last usable 4-frame clip starts at 47996.
    keys = A.features(data["clips"][:-3], len(flags))
    sums, count, high = (old[k][-1] for k in ("sums", "counts", "high"))
    directions = sums/np.linalg.norm(sums, axis=1, keepdims=True)
    best = np.empty(len(flags), float)
    for i in range(0, len(flags), 256):
        active = flags[i:i+256, None] == (2*high > count)
        values = np.stack(list(islice(keys, len(active)))) @ directions.T
        best[i:i+len(active)] = np.where(active, values, -1.).max(1)
    accepted = best >= .5
    with np.load(out/"diagnostic.npz") as f:
        require(set(f) == {"accepted", "best"}, "Wrong diagnostic fields")
        np.testing.assert_array_equal(f["accepted"], accepted, strict=True)
        np.testing.assert_allclose(f["best"], best, atol=1e-10, rtol=1e-10, strict=True)
    return diagnostic_counts(labels, accepted)


@torch.inference_mode()
def verify_selection(out, parent, model, histories, record):
    cases = E.archived(parent/"keys.npz", E.KEYS)
    keys = np.concatenate([S.lag(model.codes(torch.from_numpy(x)).numpy()) for x in np.split(histories, 16)])
    np.testing.assert_allclose(np.load(out/"breakout_keys.npy"), keys, rtol=1e-10, atol=1e-10, strict=True)
    for w in WORLDS:
        query = keys if w == "Breakout" else cases[w]
        record[w+"_route"] = S.classify(query, record["sums"])
    with np.load(out/"selection.npz") as f:
        require(set(f) == set(record), "Wrong selection fields")
        for k, x in record.items():
            if np.issubdtype(x.dtype, np.floating):
                np.testing.assert_allclose(f[k], x, atol=1e-10, rtol=1e-10, strict=True, err_msg=k)
            else:
                np.testing.assert_array_equal(f[k], x, strict=True, err_msg=k)


def training(out, frames, written, source, resume_hash, arm="Veto", n=3, saves=SAVES):
    info = json.loads((out/"info.json").read_text())
    expected = dict(arm=arm, source=source, resume_sha256=resume_hash, seed=334, saves=list(saves),
                    private=15808, shared=2683392, lr=A.LR)
    require(set(info) == set(expected) | {"device", "cuda", "torch"}
            and all(info[k] == v for k, v in expected.items()), "Wrong trial settings")
    with np.load(out/"training.npz") as f:
        require(set(f) == {"sha256", "chosen", "losses"}, "Wrong training fields")
        np.testing.assert_array_equal(f["chosen"], written, strict=True)
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(hashlib.sha256(frames).digest(), np.uint8),
                                      strict=True)
        loss = f["losses"]
    require(loss.shape == (len(written), 2) and loss.dtype == np.float32 and np.isfinite(loss).all()
            and (loss[written == n] == -1).all() and (loss[written < n] >= 0).all(),
            "Missing or spurious updates")
    return loss, info["device"]


def checkpoints(out, ids, initial, written, ticks=SNAPSHOTS):
    n = len(initial[2])
    require(len(written) == ticks[-1] and (written <= n).all(), "Invalid training length or slot")
    previous, states = initial, {}
    for t in ticks:
        clocks = initial[2]+np.bincount(written[:t], minlength=n+1)[:n]
        with np.load(out/f"{t}.npz") as f:
            require(set(f) == {"indices", "steps", "values", "moments"}, "Wrong private state")
            np.testing.assert_array_equal(f["indices"], ids, strict=True)
            np.testing.assert_array_equal(f["steps"], clocks, strict=True)
            v, m = f["values"], f["moments"]
        require(v.shape == (n, len(ids)) and m.shape == (n, 2, len(ids))
                and v.dtype == m.dtype == np.float32 and np.isfinite(v).all()
                and np.isfinite(m).all() and (m[:, 1] >= 0).all(), "Invalid optimizer state")
        idle = clocks == previous[2]
        np.testing.assert_array_equal(v[idle], previous[0][idle], strict=True)
        np.testing.assert_array_equal(m[idle], previous[1][idle], strict=True)
        previous = states[t] = v, m, clocks
    T.equal_state(states[0], initial)
    return states


def replay_first(codec, net, base, ids, frames, written, loss, states):
    values, moments, steps = (x.copy() for x in states[0])
    for lo, hi in ((0, 500), (500, 1000)):
        switches = np.flatnonzero(np.diff(written[lo:hi]))+lo+1
        edges = np.r_[lo, switches, hi]
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            j = written[a]
            if j == len(steps):
                continue
            old = values[j], moments[j], steps[j]
            v, m, costs = P.replay(codec, net, base, ids, old, frames[a:b+31].copy(), A.LR)
            np.testing.assert_array_equal(costs, loss[a:b], strict=True)
            values[j], moments[j] = v, m
            steps[j] += b-a
        T.equal_state(states[hi], (values, moments, steps))


def fingerprint(values):
    return hashlib.sha256(np.ascontiguousarray(values)).hexdigest()


def decode(forecast, targets, cpu, label):
    require(set(forecast) == {w+k for w in WORLDS for k in ("_loss", "_pixels", "_sample")},
            "Wrong forecast fields")
    decoded = {}
    for w in WORLDS:
        cost, pixels, sample = (forecast[w+k] for k in ("_loss", "_pixels", "_sample"))
        letters = w in ("A", "D")
        rows, j, example = (896, 6, [0, 384]) if letters else (1024, 7, [0])
        require(cost.shape == (rows, 2) and cost.dtype == np.float32 and (cost >= 0).all()
                and np.isfinite(cost.sum(1)).all(), "Invalid observed evidence")
        require(pixels.shape == (rows, 64, 64) and sample.shape == (len(example), 8, 64, 64)
                and pixels.dtype == sample.dtype == np.uint8, "Invalid samples")
        np.testing.assert_array_equal(sample[:, j], pixels[example], strict=True)
        alias = "Discs" if not letters else w
        selected = {alias+k: forecast[w+k][None] for k in ("_loss", "_pixels", "_sample")}
        ids, losses, rendered = cpu[w]
        V.check_candidates(selected, {alias: (ids, losses[None], rendered[None])}, f"{label}/{w}")
        if letters:
            answer = W.decode(w, pixels, {})[0]
        elif w == "Breakout":
            answer = B.detect(pixels, targets, {})
        else:
            objects = W.decode(w, pixels, {})
            answer = np.stack([objects[k][:, 1] for k in ("food", "poison")], 1)
            require(all((objects[k][:, 0] == 2).all() for k in objects), "Wrong Discs eligibility")
        decoded[w] = (cost.sum(1), answer)
    return decoded


def court_counts(rows):
    result = {}
    for k, counts in zip(("ball", "paddle"), rows.sum(0), strict=True):
        n, hits, misses = map(int, counts)
        require(n > 0 and hits+misses <= n, "Invalid Breakout counts")
        result[k] = dict(n=n, hits=hits, misses=misses)
    return result


def scores(slots, key, truth, copied):
    n = len(slots)
    names = tuple(FORCED[j] if j < len(FORCED) else f"Slot{j+1}" for j in range(n))
    methods = dict(Key=key, Auto={w: np.stack([x[w][0] for x in slots]).argmin(0) for w in WORLDS})
    for j, name in enumerate(names):
        methods[name] = {w: np.full(len(key[w]), j) for w in WORLDS}
    conflict = truth["D"] != truth["A"]
    require(int(conflict.sum()) == 13349, "Incorrect A/D targets")
    answers = {w: np.stack([s[w][1] for s in slots]) for w in WORLDS}
    report = dict(Copy=copied)
    for name, choices in methods.items():
        selected = {w: answers[w][ix, np.arange(len(ix))] for w, ix in choices.items()}
        a, d = (selected[w] == truth[w] for w in ("A", "D"))
        food, poison = selected["Discs"].sum(0)
        pct = dict(A=100*int(a.sum())/14336, D=100*int(d.sum())/14336,
                   joint=100*int((a & d & conflict).sum())/13349,
                   Discs=100*int(food)/2048, poison=100*int(poison)/2048)
        choice = {w: np.bincount(ix, minlength=n).tolist() for w, ix in choices.items()}
        report[name] = dict(pct=pct, choice=choice, **court_counts(selected["Breakout"]))
    return report


def readings(out, court, model, base, ids, states, selector, history, targets, workers, ticks=SAVES):
    """Rebuild one forecast per distinct private vector. Bind the first three to vm319."""
    inputs = B.probes(model, history)
    truth = {w: expected[0].reshape(896, 16) for w, expected in W.targets().items()}
    copied = court_counts(B.detect(history[:, -1].copy(), targets, {}))
    paths = {t: [fingerprint(v) for v in states[t][0]] for t in ticks}
    private = {fingerprint(v): v for t in ticks for v in states[t][0]}
    directory = out/"forecasts"
    require({p.stem for p in directory.glob("*.npz")} == set(private), "Unexpected forecast inventory")
    opened = E.archived(court/"Steady"/"test_0.npz", C.OPENING)
    opened.update(E.archived(court/"Steady"/"extra_0.npz", EXTRA))
    local = threading.local()

    @torch.no_grad()
    def check(token):
        if not hasattr(local, "model"):
            local.model = copy.deepcopy(model)
        weights = base["weights"].index_copy(0, torch.from_numpy(ids), torch.from_numpy(private[token]))
        cpu = V.predict_cpu(local.model, inputs, weights)
        with np.load(directory/f"{token}.npz") as f:
            arrays = dict(f)
        for j, name in enumerate(paths[ticks[0]][:3]):
            if token == name:
                for k, x in arrays.items():
                    np.testing.assert_array_equal(x, opened[k][j], strict=True, err_msg=k)
        return decode(arrays, targets, cpu, token[:12])

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        decoded = dict(zip(private, pool.map(check, private), strict=True))
    rows = {}
    for i, t in enumerate(ticks):
        key = {w: selector[w+"_route"][i] for w in WORLDS}
        rows[str(t)] = scores([decoded[k] for k in paths[t]], key, truth, copied)
    require(rows == json.loads((out/"scores.json").read_text()), "Incorrect readouts or scores")
    return rows


def decisions(rows, diagnostic, ticks=SAVES):
    require(set(rows) == set(map(str, ticks)), "Missing readings")
    first = rows[str(ticks[0])]
    failures, gains = [], []
    for t in ticks:
        r = rows[str(t)]
        key = r["Key"]
        scores_ = key["pct"]
        for kind in ("ball", "paddle"):
            r[kind] = B.rate(key, kind)
            r[kind+"_gain"] = r[kind]-B.rate(first["Key"], kind)
            r[kind+"_vs_copy"] = r[kind]-B.rate(r["Copy"], kind)
        r["d_drop"] = first["Key"]["pct"]["D"]-scores_["D"]
        r["forced_drop"] = first["Second"]["pct"]["D"]-r["Second"]["pct"]["D"]
        r["drop"] = {k: first["Key"]["pct"][k]-scores_[k] for k in ("A", "Discs", "poison")}
        tests = dict(joint=scores_["joint"] >= 60, D=scores_["D"] >= 80, food=scores_["Discs"] >= 45,
                     visual_D=r["d_drop"] <= 2, forced_D=r["forced_drop"] <= 2)
        learning = dict(ball=r["ball_gain"] >= 2, copy=r["ball_vs_copy"] >= 2)
        r["retained"], r["learned"] = all(tests.values()), all(learning.values())
        r["failed"] = [name for name, status in {**tests, **learning}.items() if not status]
        r["passed"] = not r["failed"]
        if t >= 24000:
            if not r["retained"]:
                failures.append(t)
            if not r["learned"]:
                gains.append(t)
    worst = {}
    for k in ("A", "Discs", "poison"):
        t = max(ticks, key=lambda i: rows[str(i)]["drop"][k])
        worst[k] = dict(tick=t, points=rows[str(t)]["drop"][k])
    selective = all(diagnostic[w]["passed"] for w in ("A", "D", "Discs"))
    return dict(rows=rows, diagnostic=diagnostic, selective=selective, retained=not failures,
                learned=not gains, retention_failed=failures, learning_failed=gains, worst_drop=worst,
                failed=sorted(set(failures+gains)), advance=selective and not failures and not gains)


def summarize(rows, diagnostic, flags, selected, written, states, ticks=SAVES):
    n = len(states[0][2])
    for t in ticks:
        r = rows[str(t)]
        r.update(A.changes(states[t], states[0]))
        r["proposals"] = np.bincount(selected[:t], minlength=n)[:n].tolist()
        r["writes"] = np.bincount(written[:t], minlength=n+1)[:n].tolist()
        r["refusals"] = int((selected[:t] == REFUSE).sum())
        r["paused"] = t-r["refusals"]-sum(r["writes"])
        r["skipped"] = t-sum(r["writes"])
    last = rows[str(ticks[-1])]
    counts = {k: last[k] for k in ("proposals", "writes", "refusals", "paused", "skipped")}
    return dict(**decisions(rows, diagnostic, ticks), **counts, unfamiliar=int(flags.sum()),
                longest_unfamiliar=C.longest(flags), longest_refusal=C.longest(selected == REFUSE),
                longest_proposals=[C.longest(selected == j) for j in range(n)])


def audit(out, start, cal, court, prior, vision, discs, parent, workers, replay):
    require(workers >= 1, "Expected positive worker count")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed calibration")
    limit = bounds["thresholds"]["Maximum"]
    initial, old = resume(start, ids)
    data = arrays(court, COURT)
    known = diagnostic(out, prior, old, limit)
    print("Recounted admissions on all single-world windows", known, flush=True)
    flags = data["loss"].sum(1) > limit
    record = route(A.features(data["clips"], len(flags)), flags, old)
    selected = record["chosen"]
    written = writes(old["chosen"], selected, len(initial[2]))
    checkpoint = A.digest(start/"Steady"/"240000.npz")
    costs, device = training(out, data["frames"], written, source, checkpoint)
    states = checkpoints(out, ids, initial, written)
    print("Checked private state, every clock, refusal and applied update", flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        replay_first(codec, net, base, ids, data["frames"], written, costs, states)
        print("Independent replay matched at 500 and 1000", flush=True)
    history, targets = B.open_cases()
    verify_selection(out, parent, model, history, record)
    rows = readings(out, court, model, base, ids, states, record, history, targets, workers)
    result = summarize(rows, known, flags, selected, written, states)
    control = json.loads((court/"summary.json").read_text())
    result.update(device=device, resume_sha256=checkpoint)
    for t in SAVES:
        ref = control["rows"][str(t)]
        r = rows[str(t)]
        r["vs_court"] = {k: r["Key"]["pct"][k]-ref["auto"][k] for k in r["Key"]["pct"]}
        r["vs_court"].update({k: r[k]-ref[k] for k in B.KINDS})
    archive(out/"summary.json", result, False)
    print("Selective, retained, learned", result["selective"], result["retained"], result["learned"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "start", "cal", "court", "prior", "vision", "discs", "parent"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    audit(**vars(p.parse_args()))

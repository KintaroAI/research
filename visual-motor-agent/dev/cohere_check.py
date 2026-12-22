"""Task 00363. Verify consecutive refusal blocks, per-parent evidence and acquisition."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import buffer_check as H
import circuit_check as U
import competition_check as L
import decoy_check as B
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as J
import nearby_check as N
import relative_check as R
import repack_check as D
import synapse_check as Y
import vectors_check as V
import veto_check as Q
import writer_check as W

RECORDING = {
    "frames.npy": "8cd718214a28148f5ea26da5f87733c34db1cb8f7672dde71862a292f2aae5bf",
    "clips.npy": "f91afc84f5dbbba3fabdd885aaae0fcc1e9749dc6dd6d975085de2a80d695896",
    "loss.npy": "92fb96210def0f4fc32aa1cd779eb34b6223f0ed1e47904cfce767ac60c3915c",
    "stream.npz": "4e4b04c66bfdde108bba334b5f4ca0f72b2f757c71d4e43ff77b0e23fecef8d4",
}
DECISIONS = "9709ddbfa1e3c259b52f904f214024bfdbd5f5930b46fb8d99555cbe2d0868ce"
TRAIN = "2b4d7e2d5ce52eddcb1958737b54974008cd6ad40a6d48c808570ac4029b665c"


def test_block(window, s, c, h):
    """Independently reduce one completed block using the last observation for parent selection."""
    require(len(window) == 32, "Incomplete refusal block")
    ids = np.flatnonzero((c > 0) & (2*h > c))
    scores = [float(np.dot(s[k], window[-1])/np.linalg.norm(s[k])) for k in ids]
    j = int(ids[np.argmax(scores)])
    total = np.zeros(s.shape[1], np.float32)
    for x in window:
        total += x
    return j, float(np.linalg.norm(total))/32, float(np.linalg.norm(s[j]))/int(c[j])


def route(features, flags, old, ticks=B.TICKS):
    n = len(flags)
    s = np.vstack([old["sums"][-1], np.zeros_like(old["sums"][-1, :1])])
    c, h = (np.r_[old[k][-1], np.int64(0)] for k in ("counts", "high"))
    m = np.r_[old["mapping"][-1], np.uint8(Q.REFUSE)]
    history = np.r_[old["chosen"][-31:], np.full(n, Q.REFUSE, np.uint8)]
    writes = np.full(n, B.IDLE, np.uint8)
    requests, rescued, split, rejected = np.zeros((4, n), bool)
    agreement, required, similarity, threshold = np.full((4, n), -1.)
    owner = -1
    block, tests = [], []
    snapshots = [(s.copy(), c.copy(), h.copy(), m.copy())]
    promotion = None
    for i, (x, flag) in enumerate(zip(features, flags, strict=True)):
        j, similarity[i], threshold[i], rescued[i] = R.admit(x, flag, s, c, h, history[i+30])
        requests[i] = owner < 0 and flag and j == Q.REFUSE
        if requests[i]:
            block.append(x.copy())
            if len(block) == 32:
                k, a, b = test_block(block, s, c, h)
                agreement[i], required[i], rejected[i] = a, b, a < b
                tests.append(dict(first=i-30, last=i+1, parent=int(m[k]), agreement=a, required=b,
                                  rejected=bool(rejected[i])))
                block.clear()
                if not rejected[i]:
                    split[i] = True
                    owner, promotion = int(m[k]), i
                    require(owner < 3 and (writes[i-31:i] == B.IDLE).all(), "Busy writer or base parent")
                    m[m == 3] = 4
                    j, m[4] = 4, 3
        else:
            block.clear()
        history[i+31] = j
        allowed = (0, 1, 2) if owner < 0 else (owner, 3)
        if j != Q.REFUSE and m[j] in allowed:
            s[j] += x
            c[j] += 1
            h[j] += flag
            # The allocation itself is the 32nd supporting proposal.
            start = i if promotion is None else max(i, promotion+31)
            if np.all(history[start:i+32] == j):
                writes[i] = m[j]
        if i+1 in ticks:
            snapshots.append((s.copy(), c.copy(), h.copy(), m.copy()))
    fields = dict(zip(D.FIELDS, map(np.stack, zip(*snapshots, strict=True)), strict=True))
    record = dict(**fields, ticks=np.array(ticks, np.int64), chosen=history[31:], writes=writes,
                  similarity=similarity, threshold=threshold, rescued=rescued, split=split,
                  parent=np.int64(owner), cede=np.zeros(n, bool), requests=requests,
                  held=requests & ~split, agreement=agreement, required=required, rejected=rejected)
    return record, tests


def verified(out, decoy, nearby, parent, cal, discs, old):
    for path, digest in RECORDING.items():
        require(A.digest(out/path) == A.digest(decoy/path) == digest, "Different recording "+path)
    frames = np.load(out/"frames.npy", mmap_mode="r")
    clips = np.load(out/"clips.npy", mmap_mode="r")
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed probe cutoff")
    flags = np.load(out/"loss.npy")[:B.LENGTH].sum(1) > bounds["thresholds"]["Maximum"]
    record, tests = route(A.features(clips[:B.LENGTH+28], B.LENGTH), flags, old)
    cases = E.archived(parent/"keys.npz", E.KEYS)
    queries = {w: cases[w] for w in ("A", "D", "Discs")}
    for w, stem in (("E", "letter"), ("F", "nearby"), ("Breakout", "breakout")):
        name = stem+"_keys.npy"
        require(A.digest(out/name) == A.digest(nearby/name) == D.SHA[name], "Different queries")
        queries[w] = np.load(out/name)
    D.lookup(record, queries)
    before = E.archived(decoy/"Cede"/"selection.npz", DECISIONS)
    first = int(np.flatnonzero(before["split"])[0])
    require(tests[0]["last"] == first+1 and tests[0]["parent"] == before["parent"],
            "Changed first opportunity")
    for k in ("chosen", "writes", "held", "rescued", "requests"):
        np.testing.assert_array_equal(record[k][:first], before[k][:first], strict=True)
    return frames, record, tests, first


def decision(coverage, event, live, permanent):
    false = event <= B.PREFIX
    safe = (not coverage["mixed"]["committed"] and not coverage["decoy"]["committed"]
            and not coverage["pure"]["wrong_committed"])
    acquired = coverage["pure"]["confirmed"][3] > 0 and live and permanent
    return dict(false_allocation=false, safe=safe, acquired=acquired, protection_only=safe and not acquired,
                live_passed=live, permanent_passed=permanent, advance=not false and safe and acquired)


def outcomes(out, repack, decoy, saved, views, record, prior, truth, copied, event, owner):
    rows, slow = B.readings(out/"Cede", repack, saved, views, record, prior, truth, copied, event, owner)
    for branch, prefix in ((rows, ""), (slow, "permanent_")):
        for t in B.TICKS:
            row = branch[str(t)]
            other = json.loads((decoy/"Cede"/f"{prefix}score_{t}.json").read_text())
            row["vs_decoy"] = {k: v-other["Key"]["pct"][k] for k, v in row["Key"]["pct"].items()}
    coverage = B.coverage(prior, record, B.LENGTH)
    verdict = decision(coverage, event, rows[str(B.LENGTH)]["passed"], slow[str(B.LENGTH)]["passed"])
    return dict(rows=rows, permanent=slow, split=event, parent=owner, requests=int(record["requests"].sum()),
                held=int(record["held"].sum()), rejected=int(record["rejected"].sum()), **coverage, **verdict)


def audit(out, relative, nearby, repack, decoy, vision, discs, letter, parent, cal, workers, replay):
    require(workers > 0, "Invalid worker count")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    model = F.initial(vision)
    base, source = V.original(discs, 960000)
    ids = V.expected("Vectors", model.predictor)
    old, prior, hashes, opening = U.inherit(relative, ids)
    prior[prior == 3] = B.IDLE
    folder = out/"Cede"
    movie, record, tests, first = verified(out, decoy, nearby, parent, cal, discs, old)
    costs, device = B.trace(folder, source, relative, movie, record)
    baseline = E.archived(decoy/"Cede"/"training.npz", TRAIN)
    np.testing.assert_array_equal(costs[:first], baseline["losses"][:first], strict=True)
    require(record["split"].sum() == 1, "Expected one recruitment")
    event, owner = int(np.flatnonzero(record["split"])[0])+1, int(record["parent"])
    writes = record["writes"]
    joined = D.blocks(folder, prior, writes, hashes)
    saved = D.snapshots(folder, ids, B.TICKS, opening, prior, writes, joined, event, owner)
    print("Verified refusal blocks, activation and clocks", len(tests), event, owner, flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        D.replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs, saved, joined, event, owner)
        print("Independent replay through 1000 verified", flush=True)
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    etape, etruth = L.questions(L.substitution())
    ftape, ftruth = N.questions(N.rule())
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth.update(E=etruth, F=ftruth)
    court, targets = J.open_cases()
    copied = Q.court_counts(J.detect(court[:, -1].copy(), targets, {}))
    views = N.forecasts(out, repack, saved, base["weights"].numpy()[ids], model, base, ids,
                        etape, ftape, court, targets, workers)
    result = outcomes(out, repack, decoy, saved, views, record, prior, truth, copied, event, owner)
    storage = dict(before=D.budget(3), after=D.budget(4), temporary_sum=4096*4)
    report = dict(arms={"Cede": result}, tests=tests, rejected=result["rejected"], split=event,
                  parent=owner, false_allocation=result["false_allocation"], end=B.LENGTH,
                  device=device, block=H.BLOCK, storage=storage, advance=result["advance"])
    archive(out/"summary.json", report, False)
    print("Failed tests, premature, safe, acquired, advance", result["rejected"], result["false_allocation"],
          result["safe"], result["acquired"], result["advance"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "relative", "nearby", "repack", "decoy", "vision", "discs", "letter", "parent", "cal"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    audit(**vars(parser.parse_args()))

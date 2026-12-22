"""Task 00367. Audit the motion transfer, verified control and any later untrained decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import bound_check as B
import cede_check as C
import cohere_check as G
import competition_check as L
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as J
import relative_check as R
import spread_check as S
import synapse_check as Y
import vectors_check as V
import veto_check as Q
import writer_check as W


CONTROL = {
    "Cede/selection.npz": "041212cd354fa352e19468e790ecbcd75f2f3c99a9fe27855f2b285a3c3df808",
    "Cede/training.npz": "a4c2ff313b77bc1346a25d604299baf1bf2b31a5b22b99a69d61daaf9cfa0bfe",
    "Full/selection.npz": "02d2da78c288727d2f55de1cdda0cc3d11d324b58145c7d2c2b5a1db66270b58",
    "Full/training.npz": "6f91eb6597f58907352735fac4fe5aaabcf88f47b9168764e4187e9ebf2090cd",
    "summary.json": "ab2a2d94ce346fece983e3c4d52bf9628f9b9f6ef0688718d4e1c6c1d6a23619",
}
FIELDS = ("sums", "counts", "high", "mapping")


def route(features, flags, old, ticks, exception=None):
    """Review each complete request block using its individual input vectors."""
    n = len(flags)
    require(ticks[0] == 0 and ticks[-1] == n, "Wrong route horizon")
    s, c, h, m = (old[k][-1].copy() for k in FIELDS)
    np.testing.assert_array_equal(m, [0, 0, 1, 2])
    states = [(s.copy(), c.copy(), h.copy(), m.copy())]
    history = np.r_[old["chosen"][-31:], np.full(n, Q.REFUSE, np.uint8)]
    writes = np.full(n, 3, np.uint8)
    requests, rescued, cede, rejected = np.zeros((4, n), bool)
    agreement, required, similarity, threshold = np.full((4, n), -1.)
    cosine, isolated = np.full(n, -1.), np.zeros(n, bool)
    block, tests = [], []
    release = None
    for i, (x, flag) in enumerate(zip(features, flags, strict=True)):
        j, similarity[i], threshold[i], rescued[i] = R.admit(x, flag, s, c, h, history[i+30])
        # Only slot zero has two keys. Eligibility is separate from the
        # inactivity check at the time of an actual transfer.
        requests[i] = flag and j == Q.REFUSE and release is None and (2*h[:2] <= c[:2]).all()
        if requests[i]:
            block.append(x.copy())
            if len(block) == 32:
                k, a, b = G.test_block(block, s, c, h)
                if exception is not None:
                    cosine[i], isolated[i] = exception(block, s, c)
                block.clear()
                agreement[i], required[i], rejected[i] = a, b, a < b and not isolated[i]
                tests.append(dict(first=i-30, last=i+1, parent=int(m[k]), agreement=a,
                                  required=b, rejected=bool(rejected[i])))
                if exception is not None:
                    tests[-1].update(cosine=float(cosine[i]), isolated=bool(isolated[i]))
                if not rejected[i]:
                    require((writes[i-31:i] == 3).all(), "Reclaimed busy slot")
                    release, cede[i] = i, True
                    for v in (s, c, h):
                        v[0] += v[1]
                        v[1] = 0
                    m[:2], j = [3, 0], 1
        else:
            block.clear()
        history[i+31] = j
        if j != Q.REFUSE and m[j] != 3:
            s[j] += x
            c[j] += 1
            h[j] += flag
            # The release itself supplies the first 32 supporting proposals.
            start = i if release is None else max(i, release+31)
            if (history[start:i+32] == j).all():
                writes[i] = m[j]
        if i+1 in ticks:
            states.append((s.copy(), c.copy(), h.copy(), m.copy()))
    fields = dict(zip(FIELDS, map(np.stack, zip(*states, strict=True)), strict=True))
    record = dict(**fields, ticks=np.asarray(ticks, np.int64), chosen=history[31:], writes=writes,
                  threshold=threshold, similarity=similarity, requests=requests, held=requests & ~cede,
                  cede=cede, rescued=rescued, agreement=agreement, required=required, rejected=rejected)
    if exception is not None:
        record.update(cosine=cosine, isolated=isolated)
    return record, tests


def evidence(record, tests):
    return dict(cede=C.release(record), rejected=int(record["rejected"].sum()), tests=tests,
                accepted=int((record["chosen"] != Q.REFUSE).sum()))


def diagnostic(folder, clips, flags, old, observed, tests, exception):
    path = folder/"extended_route.npz"
    if C.release(observed) is not None:
        require(not path.exists(), "Unexpected untrained continuation")
        return None
    require(len(observed["chosen"]) == 6000, "Trained through a failed screen")
    later, blocks = route(A.features(clips, len(flags)), flags, old, L.SAVES, exception)
    C.K.selection(path, later)
    for k, v in later.items():
        np.testing.assert_array_equal(v[:len(observed[k])], observed[k], strict=True, err_msg=k)
    require(blocks[:len(tests)] == tests, "Different screen decisions")
    return evidence(later, blocks)


def same_training(out, relative, costs, ticks, arm):
    """If transfers agree, compare every common checkpoint, forecast and assignment."""
    source, dest = relative/arm, out/"Cede"
    with np.load(source/"selection.npz") as prior, np.load(dest/"selection.npz") as record:
        for k in prior:
            if arm == "Full" and k in ("requests", "held"):
                continue
            x = record[k]
            np.testing.assert_array_equal(prior[k][:len(x)], x, strict=True, err_msg=k)
    with np.load(source/"training.npz") as prior:
        np.testing.assert_array_equal(prior["losses"][:len(costs)], costs, strict=True)
    for t in ticks:
        for prefix in ("", "slow_", "pending_"):
            name = f"{prefix}{t}.npz"
            with np.load(source/name) as x, np.load(dest/name) as y:
                require(set(x) == set(y), "Mismatched checkpoint fields")
                for k in x:
                    np.testing.assert_array_equal(x[k], y[k], strict=True, err_msg=name)
        name = f"score_{t}.json"
        require(json.loads((source/name).read_text()) == json.loads((dest/name).read_text()),
                "Different matched scores")
    for path in (out/"forecasts").glob("*.npz"):
        require(A.digest(path) == A.digest(relative/"forecasts"/path.name), "Different matched forecasts")
    if arm == "Full":
        with np.load(dest/"extended_route.npz") as x, np.load(source/"selection.npz") as y:
            for k in (set(x) & set(y)) - {"requests", "held"}:
                np.testing.assert_array_equal(x[k], y[k], strict=True, err_msg=k)


def contrast(relative, record, costs, tests, ticks):
    """Compare with the archived vm-00337 Cede control, up to the trained horizon."""
    for path, digest in CONTROL.items():
        require(A.digest(relative/path) == digest, "Changed vm-00337 "+path)
    summary = json.loads((relative/"summary.json").read_text())["arms"]["Cede"]
    with np.load(relative/"Cede"/"selection.npz") as f:
        prior = dict(f)
    event = C.release(prior)
    require(event == summary["cede"] == tests[0]["last"], "First opportunity changed")
    common = len(costs) if C.release(record) == event else event-1
    for k in ("writes", "chosen", "rescued", "held", "cede", "requests"):
        np.testing.assert_array_equal(prior[k][:common], record[k][:common], strict=True)
    with np.load(relative/"Cede"/"training.npz") as f:
        np.testing.assert_array_equal(costs[:common], f["losses"][:common], strict=True)
    rows = {}
    for i, t in enumerate(ticks):
        require(prior["ticks"][i] == t, "Mismatched comparison time")
        measured = json.loads((relative/"Cede"/f"score_{t}.json").read_text())
        row = summary["rows"][str(t)]
        require(all(row[k] == v for k, v in measured.items()), "Different original scores")
        changes = {w: int((record[w+"_route"][i] != prior[w+"_route"][i]).sum()) for w in C.WORLDS}
        if t <= common:
            require(not any(changes.values()), "Different common readout")
        rows[str(t)] = dict(Key=row["Key"], changes=changes, paddle=row["paddle"], ball=row["ball"],
                            committed=row["committed"], writes=row["writes"])
    return dict(cede=event, common=common, rows=rows)


def forecasts(out, fresh, model, base, ids, reference, histories, watched, targets,
              visible, ticks, release, workers):
    # The shared checker reads the first branch's opening weights for exact
    # comparisons to vm-00332. Use that position for the only branch here.
    key = C.ARMS[0]
    checked = C.predictions(out, fresh, model, base, ids, reference, histories, watched, targets,
                            {key: visible}, ticks, {key: release}, workers)
    return {("Cede", t): checked[key, t] for t in ticks}


def audit(out, vision, discs, fresh, previous, court, veto, letter, parent, cal, cede,
          relative, workers, replay, arms, exception=None, supplement=None):
    require(workers > 0 and arms == ["Cede"], "Expected Cede only")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    folder = out/"Cede"
    with np.load(folder/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, 48000), "Unexpected horizon")
    ticks = tuple(t for t in L.SAVES if t <= end)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    reference = base["weights"].numpy()[ids], base["moments"].numpy()[:, ids], np.int64(base["updates"])
    old, before, hashes, opening = C.inherit(fresh, ids)
    resume = A.digest(fresh/"Empty"/"48000.npz")
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed reference calibration")
    frames, clips, losses = C.recording(out, previous, court, model, base)
    for name in ("frames.npy", "clips.npy", "loss.npy", "stream.npz"):
        require(A.digest(out/name) == A.digest(cede/name) == A.digest(relative/name),
                "Different recording "+name)
    flags = losses.sum(1) > bounds["thresholds"]["Maximum"]
    record, tests = route(A.features(clips[:end+28], end), flags[:end], old, ticks, exception)
    extra = diagnostic(folder, clips, flags, old, record, tests, exception)
    print("Verified refusal blocks", len(tests), "release", C.release(record), flush=True)
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    cases, histories, etruth = B.questions(parent, model)
    watched, targets = J.open_cases()
    cases["Breakout"] = np.concatenate([S.lag(model.codes(torch.from_numpy(x)).detach().numpy())
                                       for x in np.split(watched, 16)])
    for root, name, digest, w in ((fresh, "letter_keys.npy", C.D.LETTER_KEYS, "E"),
                                  (veto, "breakout_keys.npy", C.COURT_KEYS, "Breakout")):
        require(A.digest(root/name) == A.digest(out/name) == digest, "Changed extra keys")
        np.testing.assert_allclose(cases[w], np.load(out/name), rtol=1.e-10, atol=1.e-10, strict=True)
    R.lookup(record, cases)
    costs, device = C.trace(folder, source, resume, ticks, frames, record)
    control = contrast(relative, record, costs, tests, ticks)
    release, writes = C.release(record), record["writes"]
    if release is None or release == control["cede"]:
        control["identical_to"] = "Full" if release is None else "Cede"
        same_training(out, relative, costs, ticks, control["identical_to"])
    joined = C.joined_blocks(folder, before, hashes, writes)
    saved = C.snapshots(folder, ticks, ids, reference, before, opening, writes, joined, release)
    if replay:
        codec, net = V.initial(vision, "cuda")
        C.replay_prefix(codec, net, base, ids, reference, before, opening, frames, writes,
                        costs, saved, joined, release)
        print("Independent replay verified first 1000 ticks", flush=True)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    copied = Q.court_counts(J.detect(watched[:, -1].copy(), targets, {}))
    checked = forecasts(out, fresh, model, base, ids, reference, histories, watched, targets,
                        saved[0], ticks, release, workers)
    target = R.summarize(folder, record, checked, truth, copied, saved[0], before, ticks)
    target.update(evidence(record, tests))
    for t in ticks:
        if t <= control["common"]:
            require(target["rows"][str(t)]["Key"] == control["rows"][str(t)]["Key"],
                    "Different common forecasts")
    require(end == 6000 or target["proceed"], "Continued despite failed screen")
    result = dict(arms=dict(Cede=target), end=end, device=device, block=C.H.BLOCK,
                  control=control, diagnostic=extra, proceed=target["proceed"],
                  advance=target["advance"], full=target["full"])
    if supplement is not None:
        result.update(supplement(record, tests, target))
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "fresh", "previous", "court", "veto", "letter",
                 "parent", "cal", "cede", "relative"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--arms", nargs="+", choices=("Cede",), required=True)
    audit(**vars(p.parse_args()))

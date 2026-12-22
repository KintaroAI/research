"""Task 00386. Audit a bank of five different vm-00241 training states."""
import copy
import hashlib
import json

import numpy as np
import torch

import five_check as C
from folio_check import require

# Ordered by position in the bank. Pin the source files independently of the trainer.
SOURCES = (
    (960000, "c1634f3bd196a34d5717ea611358c17bd5c6ae3bb44dc6aaa501aafb2a560581"),
    (959500, "58318d2045304fc6e201da9d6a832c46980952a66a2a3f1de59f3f85e31e436b"),
    (720000, "9b94e99dd744b3fbab598e5eed1bd552f6118abbcceffecec2f17edb958b8753"),
    (963000, "8080c66d69ec17d38e2423805d234bf2dc398fc214296b63495e09b7bbc116b2"),
    (972000, "e0bac0fc197b34fd6ca1651a0172bc9f863097c7a85f64c5b385cb41c451ea48"),
)
PRIOR = tuple(tick//500*469 for tick, _ in SOURCES)


def parents(discs):
    """Return ordered digests of the unmodified weights and Adam moments."""
    rows, source, weights = [], [], set()
    for (tick, digest), prior in zip(SOURCES, PRIOR, strict=True):
        path = discs/"Run"/f"{tick}.pt"
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Wrong vm-00241 source")
        state = C.A.checkpoint(path.parent, tick, "Pixels")
        require(state["updates"] == prior, "Wrong parent clock")
        w, m = state["weights"].numpy(), state["moments"].numpy()
        require(w.dtype == m.dtype == np.float32, "Wrong parent precision")
        weights.add(hashlib.sha256(w).digest())
        rows.append(C.digest(w, m))
        source.append(dict(experiment=241, tick=tick, sha256=digest))
    require(len(weights) == C.N, "Duplicate parent weights")
    return np.stack(rows), source


def check_overlap(plan):
    """All five sources share a trajectory. Its longest prefix contains their union."""
    last = max(t for t, _ in SOURCES)//500
    prior = C.A.C.inputs("Discs", False)[:last]
    require(len(prior) == last and {w for w, _ in prior} == {"A", "Discs"}, "Unexpected pretraining")
    seen = {C.A.C.identity(b) for b in C.A.C.C.grids()}
    require(len(seen) == 128, "Repeated open board")
    motion = set()
    for world, i in [*prior, *plan]:
        if world == "Discs":
            require(i not in motion, "Repeated motion episode")
            motion.add(i)
        else:
            key = C.A.C.identity(C.A.grid(world, i))
            require(key not in seen, "Overlapping board orbits")
            seen.add(key)


def checkpoint(folder, t, full, writers, history):
    record = json.loads((folder/f"state_{t}.json").read_text())
    w, m, steps = (record[k] for k in ("weights", "moments", "steps"))
    require(len(w) == C.N and ((full and len(m) == C.N) or (not full and m is None)), "Bad checkpoint")
    clocks = np.asarray(PRIOR) + 469*np.bincount(writers[:t//500], minlength=C.N)
    np.testing.assert_array_equal(np.array(steps), clocks, strict=True)
    weights = np.stack([C.content(folder/"weights", token, (C.WIDTH,)) for token in w])
    moments = None
    if full:
        moments = np.stack([C.content(folder/"moments", token, (2, C.WIDTH)) for token in m])
        require((moments[:, 1] >= 0).all(), "Negative second moment")
        hashes = np.stack([C.digest(a, b) for a, b in zip(weights, moments, strict=True)])
        np.testing.assert_array_equal(hashes, history[t//500], strict=True)
    return weights, moments, clocks, w, m


def states(folder, log, ticks, bounds, episodes, codec, net, base, replay):
    writers, costs, losses, history = log
    # At tick zero checkpoint() also matches every saved row to this history.
    np.testing.assert_array_equal(history[0], base, strict=True)
    previous, expected = None, None
    tokens, optimizer, count = {}, set(), 0
    for t in ticks:
        weights, moments, clocks, names, m = checkpoint(folder, t, t in bounds, writers, history)
        tokens[t] = names
        if m is not None:
            optimizer.update(m)
        if previous is not None:
            idle = previous[0] == clocks
            np.testing.assert_array_equal(previous[1][idle], weights[idle], strict=True)
        previous = clocks, weights
        if expected is not None:
            np.testing.assert_array_equal(weights, expected, strict=True)
            expected = None
        if t in episodes:
            i, x = t//500, episodes[t]
            np.testing.assert_array_equal(C.A.evidence(codec, net, weights, x), costs[i], strict=True)
            if replay and t in bounds:
                j = writers[i]
                require(t+500 in ticks, "Missing replay checkpoint")
                expected = weights.copy()
                expected[j] = C.A.replay(codec, net, x, weights[j], moments[j], clocks[j], losses[i])
                count += 469
    require(expected is None, "Unverified replayed state")
    require({p.stem for p in (folder/"weights").glob("*.npy")}
            == {k for keys in tokens.values() for k in keys}, "Unexpected predictor file")
    require({p.stem for p in (folder/"moments").glob("*.npy")} == optimizer, "Unexpected moments file")
    return tokens, count


def audit(out, vision, discs, tape, workers, replay):
    require(workers > 0, "Invalid worker count")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    bounds, ticks, plan = C.schedule(C.VISITS)
    check_overlap(plan)
    hashes, episodes = C.recording(tape, plan, ticks)
    base, source = parents(discs)
    codec, net = C.A.initial(vision, "cuda")
    reader = copy.deepcopy(net)
    logs = [C.trace(out/arm, hashes) for arm in C.ARMS]
    prefix = C.shared_prefix(logs)
    truth, inputs = C.W.targets(), C.cases(codec)
    reports, devices = {}, {}
    for arm, log in zip(C.ARMS, logs, strict=True):
        folder = out/arm
        info = json.loads((folder/"info.json").read_text())
        expected = dict(arm=arm, seed=1, source=source, visits=[list(v) for v in C.VISITS],
                        saves=list(ticks), n=C.N, margin={"Greedy":0., "Quarter":.25}[arm],
                        lr=3e-5, prior_updates=list(PRIOR), frames_sha256=C.W.S.TAPE,
                        base_sha256=C.W.F.SHA256, model=codec.cfg)
        require(all(info[k] == v for k, v in expected.items()), "Incorrect metadata")
        devices[arm] = info["device"]
        tokens, count = states(folder, log, ticks, bounds, episodes, codec, net, base, replay)
        print(arm, "checked", len(ticks), "states,", len(episodes),
              "suffix decisions from pixels and", count, "optimizer updates", flush=True)
        cache = C.verify_candidates(folder, tokens, codec, reader, inputs, workers)
        rows, fixed = {}, {}
        for t in ticks:
            rows[str(t)], fixed[str(t)] = C.reading(folder/f"test_{t}.json", tokens[t], cache, truth)
        result = C.report(rows, fixed, log[0], C.VISITS, bounds, ticks, 48000)
        result.update(forecasts=len(cache), replay_updates=count, states=len(ticks),
                      evidence_checks=len(episodes))
        reports[arm] = result
        print(arm, len(cache), "unique forecasts, first pass", result["first_pass"],
              "old failures", result["old_failures"], "late failures", result["late_failures"], flush=True)
    require(len(set(devices.values())) == 1, "Unmatched hardware")
    result = dict(arms=reports, devices=devices, common_episodes=prefix,
                  end=ticks[-1], saves=list(ticks))
    C.archive(out/"summary.json", result, False)
    return result

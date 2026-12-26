"""Task 00462. Independently replay the vm445 continuation, all probes and frozen game."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cursor_check import array, distance, require
import eight_verify as check
import latent_wm
from ratecontrol_check import exact, manifest, verified
from twopass_eval import load_checkpoint


PARENT = "9a4cc3db12e2a4b58adc18ecd78e72cc8490d0734c3a0e29fffb4f1bb8066e09"
FIRST, END, LIVE = 100000, 500000, 12000
PROBES = tuple(range(FIRST, END+1, 50000))
CHECKPOINTS = (FIRST, FIRST+500, *PROBES[1:-1], END-500, END)
COMMANDS = "UDLRC"


def read(path):
    return json.loads(path.read_text())


def boundary(stream, previous, samples):
    """Prove the seven open forecasts cross the join and mature in the correct order."""
    start, end = len(previous["actions"]), len(stream["actions"])
    require(stream.keys() == previous.keys(), "Different stream fields")
    for name, x in previous.items():
        exact(stream[name][:start], x, "original "+name)
    ticks = samples["ticks"]
    windows = array(samples["windows"], (len(ticks), 32, 64, 64), np.uint8, "sampled windows")
    require(ticks.dtype.kind in "iu" and np.all(np.diff(ticks.astype(int)) > 0)
            and np.array_equal(ticks[:7], np.arange(start+1, start+8)) and ticks[-1] == end,
            "Missing boundary windows")
    for tick, packed in zip(ticks.astype(int), windows, strict=True):
        exact(packed, check.history(stream, tick, 32), f"training window {tick}")
    for j in range(7):
        # The first new target starts at old decision 99,994. Its historical
        # context and seven labels survive independently in the old archive.
        expected = check.history(previous, start, 31-j)
        exact(windows[j, :len(expected)], expected, "unfinished forecast")


def snapshot(folder, tick):
    with np.load(folder/f"optimizer/{tick}.npz", allow_pickle=False) as opt:
        w = array(opt["weights"], (check.WIDTH,), np.float32, "snapshot")
        require(np.isfinite(w).all(), "Nonfinite snapshot")
        if tick != END-500:  # Additional optimizer state for the suffix replay only.
            exact(check.weights(folder, tick), w, "predictor vs Adam")
        exact(opt["steps"], np.int64(tick-7), "global update clock")
        for key in ("m", "v"):
            x = array(opt[key], (check.WIDTH,), np.float32, key)
            require(np.isfinite(x).all() and np.any(x), "Invalid optimizer state")
            if key == "v":
                require((x >= 0).all(), "Negative second moment")
    return w


def film_hash(d):
    """Regenerate every frame in chunks, including the blank command padding."""
    h = hashlib.sha256()
    h.update(np.repeat(check.feedback(d["before"][:1]), 24, axis=0))
    for i in range(0, len(d["actions"]), 2048):
        batch = slice(i, i+2048)
        h.update(check.feedback(d["after"][batch], d["actions"][batch], d["lights"][batch]))
    return h.hexdigest()


def training(out, parent, model, net):
    folder = out/"demo"
    d = check.load(folder/"stream.npz")
    require(len(d["actions"]) == END, "Missing demonstrations")
    samples = check.load(folder/"audit.npz")
    boundary(d, check.load(parent/"demo/stream.npz"), samples)
    check.transitions(d, demo=True)
    check.seeded(d, demo=True)
    conf = read(folder/"config.json")
    expected = dict(start=FIRST, stop=END, parent=PARENT, original=check.INITIAL,
                    rate=3.e-5, vision=check.VISION, world=46001, light=46003, video=film_hash(d))
    require(all(conf[k] == v for k, v in expected.items()), "Wrong demonstration settings or pixels")
    losses = np.load(folder/"losses.npy", allow_pickle=False)
    array(losses, (END-FIRST, 2), np.float32, "continuation losses")
    require(np.isfinite(losses).all() and (losses >= 0).all() and (losses[:, 1] <= 1).all(),
            "Invalid continuation losses")
    hashes, delta = {}, []
    for t in CHECKPOINTS:
        w = snapshot(parent/"demo" if t == FIRST else folder, t)
        hashes[t] = check.digest(w)
        if t < END:
            # Recompute the very next loss at each saved weight without making any updates.
            _, terms = check.predict(model, net, w, check.history(d, t+1, 32)[None])
            delta.append(abs(losses[t-FIRST]-np.asarray(terms)))
    require(len(set(hashes.values())) == len(CHECKPOINTS), "Repeated checkpoint")
    require(np.max(delta) < .0002, "CPU losses disagree")
    print("Verified prefix, seeded stream, seven outstanding forecasts,",
          len(samples["ticks"]), "windows,", len(hashes), "Adam snapshots and", len(delta),
          "CPU losses. Maximum differences", np.max(delta, axis=0), flush=True)
    return hashes


def paired_counts(old, new, eligible):
    """Count transitions only for examples whose labels are known at that horizon."""
    code = 2*old.astype(np.int8) + new
    names = ("neither", "rescued", "lost", "both")
    return {name: ((code == i) & eligible).sum(axis=0).tolist() for i, name in enumerate(names)}


def pairs(old, new, probes, stop):
    """Compare all probe outcomes with the original 100k games on the same starts."""
    answer = {}
    valid = np.arange(8) < stop[:, None]
    for key, group in check.GROUPS.items():
        row = answer[key] = dict(clicks=paired_counts(old["hit"][group] > 0,
                                                     new["hit"][group] > 0, True))
        if key == "detour":
            continue
        ids = slice(180) if key == "clear" else slice(180, 360)
        measures = []
        for x in (old, new):
            accurate = (x["decoded"][ids] == probes["future"]).all(axis=-1)
            called = x["predicted"][ids] == probes["teacher"]
            measures.append(dict(first=called[:, 0], exact=accurate,
                                 prefix=np.cumsum(~accurate, axis=1) == 0,
                                 joint_prefix=np.cumsum(~accurate | ~called, axis=1) == 0))
        for name in measures[0]:
            row[name] = paired_counts(measures[0][name], measures[1][name],
                                      True if name == "first" else valid)
    return answer


def evaluation(out, parent, model, net, hashes):
    folder = out/"eval"
    probes = check.load(parent/"eval/probes.npz")
    opening = check.check_probes(probes, model)
    stop = distance(*probes["starts"][:180, :2].T)
    old = check.load(parent/"eval/demo_100000.npz")
    score = read(folder/"summary.json")
    same = np.repeat(probes["starts"][:180, None], 8, axis=1)
    predicted = check.read(probes["ceiling"]).argmax(axis=-1)
    restored = check.horizons(check.positions(probes["ceiling"]), probes["future"],
                              stop, predicted, probes["teacher"])
    require(score["ceiling"] == restored and
            score["copy"] == check.horizons(same, probes["future"], stop), "Incorrect controls")
    detour = check.GROUPS["detour"]
    for t in PROBES:
        label = str(t)
        rows = check.load(folder/f"demo_{t}.npz")
        require(str(rows["weights_sha256"]) == hashes[t], "Wrong evaluation checkpoint")
        if t == FIRST:
            for key in old:
                exact(rows[key], old[key], "original test "+key)
        hit, states = check.real_feedback(rows, opening, probes)
        proposed = array(rows["detour_forecast"], (144, 8, 64, 64), np.uint8, "detour forecasts")
        levels = check.read(proposed)
        exact(levels[:, 0], rows["totals"][detour, 0], "detour decisions")
        own = check.own(states[detour, 0], check.positions(proposed), levels.argmax(-1))
        require(own == score["detour_own"][label], "Wrong predicted detours")
        measured = check.counts(probes, hit, states, rows, stop)
        require(measured == score["demo"][label], "Frozen counts "+label)
        require(pairs(old, rows, probes, stop) == score["paired"][label], "Paired counts "+label)
        warm = measured["warm"]
        h = warm["horizons"]
        criteria = dict(warm_clicks=warm["clicks"] >= 145, first_board_gain=h["exact"][0] > 29,
                        second_prefix_gain=h["prefix"][1] > 4, joint_prefix_gain=h["joint_prefix"][1] > 4)
        require(score["criteria"][label] == criteria, "Wrong frozen criteria")
        w = check.weights(parent/"demo" if t == FIRST else out/"demo", t)
        # Match reset, detour and moving starts at every saved model.
        ix = [0, 179, 180, 323, 324, 503]
        generated, _ = check.predict(model, net, w, opening[ix])
        actual = np.concatenate((rows["forecast"][[0, 179]], proposed[[0, -1]],
                                 rows["forecast"][[180, 359]]))
        maximum = check.close_pixels(generated, actual, label)
        print(t, "verified clear, warm and detour clicks",
              *(measured[name]["clicks"] for name in ("clear", "warm", "detour")),
              "maximum CPU pixel difference", maximum, flush=True)


def trajectory(d, ties, start, end):
    """Count unchanged states, attempts and longest runs in a half-open interval."""
    counts = dict.fromkeys(COMMANDS, 0)
    clicks = still = unchanged = last = failures = 0
    best = 0
    for t in range(start, end):
        cmd = COMMANDS[d["actions"][t]]
        counts[cmd] += 1
        if d["hit"][t]:
            last = t+1
            clicks += 1
        elif cmd == "C":
            failures += 1
        previous, current = d["before"][t], d["after"][t]
        still += int(previous[0] == current[0])
        unchanged += int(tuple(previous) == tuple(current))
        if t == start or d["actions"][t] != d["actions"][t-1]:
            first = t
        if t-first+1 > best:
            best = t-first+1
            longest = dict(command=cmd, length=best, start=first+1, end=t+1)
    return dict(ticks=end-start, clicks=clicks, timeouts=int(d["timeout"][start:end].sum()),
                ties=int(ties[start:end].sum()), unchanged=unchanged, commands=counts,
                misses=failures, still_cursor=still, last_hit=last, longest=longest)


def horizon_counts(d, choices, decoded):
    """Visit each horizon in order and stop looking at outcomes once the scene refreshes."""
    keys = ("commands", "agreed", "boards", "exact", "copy", "changed",
            "exact_changed", "joint", "joint_prefix")
    matrix = np.zeros((len(keys), 8), np.int64)
    n = len(d["actions"])
    for i in range(n):
        perfect = True
        original = tuple(d["before"][i])
        for h in range(min(8, n-i)):
            t = i+h
            agreed = choices[i, h] == d["actions"][t]
            matrix[0, h] += 1
            matrix[1, h] += agreed
            if d["hit"][t] or d["timeout"][t]:
                break
            result = tuple(d["after"][t])
            right = tuple(decoded[i, h]) == result
            copied = result == original
            joint = agreed and right
            perfect = perfect and joint
            matrix[2:, h] += (True, right, copied, not copied, right and not copied, joint, perfect)
    return dict(zip(keys, matrix.tolist(), strict=True))


def sessions(d, ties):
    totals = trajectory(d, ties, 0, LIVE)
    totals["by_1000"] = [dict(through_tick=t, **trajectory(d, ties, t-1000, t))
                         for t in range(1000, LIVE+1, 1000)]
    return totals


def history_scores(parent):
    """Recount historical behavior. Preserve the original, hash-verified forecast scores."""
    d = check.load(parent/"play/stream.npz")
    original = read(parent/"play/issued.json")
    require(original["ties"] == 0, "Unexpected vm445 command ties")
    result = sessions(d, np.zeros(LIVE, bool))
    result["horizons"] = original["horizons"]
    return result


def play_hands(d, audit):
    ticks = audit["ticks"]
    require(ticks.dtype.kind in "iu" and (np.diff(ticks.astype(int)) > 0).all()
            and np.array_equal(ticks[:8], np.arange(1, 9)) and ticks[-1] == len(d["actions"]),
            "Bad frozen sample schedule")
    true = np.stack([check.history(d, t-1, 24) for t in ticks.astype(int)])
    exact(audit["hands"], true, "inputs before first-frame decision")
    return true


def divergence(old, new, original, frozen):
    """First byte, command and state differences. Before tick nine no update can matter."""
    exact(original[:8], frozen[:8], "pre-update forecasts")
    exact(old["lights"], new["lights"], "matched command texture")
    for key in ("before", "after", "actions", "hit", "timeout"):
        exact(old[key][:8], new[key][:8], "pre-update "+key)

    def first(a, b):
        require(a.shape == b.shape and a.dtype == b.dtype, "Different trace shapes")
        for t, (left, right) in enumerate(zip(a, b, strict=True), 1):
            if left.tobytes() != right.tobytes():
                return t
        return None

    result = dict(forecast=first(original, frozen), action=first(old["actions"], new["actions"]),
                  board=first(old["after"], new["after"]), same_prefix=8)
    events = [result[k] or len(frozen)+1 for k in ("forecast", "action", "board")]
    require(events == sorted(events), "Effect before first observed difference")
    return result


def frozen_game(out, parent, model, net, tick, final_hash):
    folder = (out/"control" if tick == FIRST else out)/"play"
    expected = dict(demonstrations=tick, updates=0, ticks=LIVE, vision=check.VISION,
                    world=46002, lights=46004, weights={str(t): final_hash for t in range(0, LIVE+1, 1000)})
    config = read(folder/"config.json")
    require(all(config[k] == v for k, v in expected.items()), "Weights or play configuration changed")
    d = check.load(folder/"stream.npz")
    require(len(d["actions"]) == LIVE, "Incomplete frozen game")
    check.transitions(d)
    check.seeded(d, demo=False)
    audit = check.load(folder/"audit.npz")
    frames = np.load(folder/"forecasts.npy", mmap_mode="r", allow_pickle=False)
    array(frames, (LIVE, 8, 64, 64), np.uint8, "issued forecasts")
    history = play_hands(d, audit)
    w = check.weights(parent/"demo" if tick == FIRST else out/"demo", tick)
    cpu, _ = check.predict(model, net, w, history)
    delta = check.close_pixels(cpu, frames[audit["ticks"]-1], "frozen play")
    levels = check.read(frames)
    choices = levels.argmax(-1).astype(np.int8)
    exact(choices[:, 0], d["actions"], "acted command")
    ties = (levels[:, 0] == levels[:, 0].max(-1, keepdims=True)).sum(-1) > 1
    decoded = np.concatenate([check.positions(frames[lo:lo+128]) for lo in range(0, LIVE, 128)])
    totals = sessions(d, ties)
    totals["horizons"] = horizon_counts(d, choices, decoded)
    totals["historical"] = history_scores(parent)
    saved = read(folder/"issued.json")
    for key, measurement in totals.items():
        require(saved[key] == measurement, "Unexpected live metric "+key)
    if tick == FIRST:
        old = check.load(parent/"play/stream.npz")
        original = np.load(parent/"play/forecasts.npy", mmap_mode="r", allow_pickle=False)
        expected_delta = divergence(old, d, original, frames)
        require(read(out/"control/divergence.json") == expected_delta, "Incorrect first difference")
        print("Compared frozen and live 100k forecasts", expected_delta)
    print(tick, "replayed all 12k decisions, 96k forecast frames and", len(history),
          "CPU forecasts. Largest pixel difference", delta)
    print("Clicks", totals["clicks"], "last hit", totals["last_hit"],
          "final 1k clicks", totals["by_1000"][-1]["clicks"], "longest", totals["longest"])


def verify(out, parent, vision, control_only=False):
    files = manifest(parent, PARENT)
    required = ["demo/weights/100000.npy", "demo/optimizer/100000.npz",
                "play/stream.npz", "play/issued.json", "play/forecasts.npy"]
    if not control_only:
        required.extend(("demo/stream.npz", "eval/probes.npz", "eval/demo_100000.npz"))
    for key in required:
        verified(parent, files, key)
    with (vision/"Moving/vision_40000.pt").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == check.VISION, "Wrong vision")
    model = load_checkpoint(vision/"Moving", "Moving", 40000, "cpu")
    net = latent_wm.Model(model.cfg).predictor.eval().requires_grad_(False)
    if control_only:
        digest = check.digest(snapshot(parent/"demo", FIRST))
        frozen_game(out, parent, model, net, FIRST, digest)
        return
    hashes = training(out, parent, model, net)
    evaluation(out, parent, model, net, hashes)
    for t in (FIRST, END):
        frozen_game(out, parent, model, net, t, hashes[t])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "parent", "vision"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--control-only", action="store_true")
    verify(**vars(parser.parse_args()))

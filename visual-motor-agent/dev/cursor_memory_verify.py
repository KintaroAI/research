"""Task 00501. Independently replay the cursor histories, memory payloads and scores on CPU."""
import json
from pathlib import Path

import numpy as np
import torch

import cursor_memory as study
from cursor_check import require
import eight_verify as original
import mazecursor
import mazecursor_verify as check
from pairadapt_verify import HELD
import printed_train

COUNT = 288
RECORDS = 4 * COUNT
SLOTS = dict(Full=16, Mean=2, Time=6, Random=6, Fixed=6, Adaptive=6)


def observations(pixels):
    """Independent sprite gain and bright-square routines from the cursor audit."""
    parts = []
    for x in np.split(pixels.reshape(-1, 4, 64, 64), 24):
        votes = original.read(x)
        command = np.argsort(-votes, axis=-1)[..., 0]
        command[(np.sort(votes)[..., -2] == votes.max(-1))] = -1
        parts.append(np.concatenate((check.decode(x), command[..., None]), -1))
    return np.concatenate(parts).reshape(*pixels.shape[:-2], 4)


def replay(data):
    """Keep the held maze enumeration. Recompute physical effects, lamps and every input pixel."""
    cases, walls = mazecursor.held_layouts()
    require(original.digest(np.array(sorted(walls), np.int64)) == HELD, "Wrong held wall bank")
    require(len(cases) == COUNT and len({c[0][2] for c in cases}) == COUNT, "Layout count")
    starts = np.asarray([c[0] for c in cases], dtype=np.int64)
    distances = check.distances(starts)
    length = distances[np.arange(COUNT), starts[:, 0]]
    np.testing.assert_array_equal(length, [len(c[1]) for c in cases])
    for band, (a, b) in zip(np.split(length, 3), [(8, 11), (12, 15), (16, 20)], strict=True):
        require(((a <= band) & (band <= b)).all(), "Distance bands changed")

    states, actions, where = [data[k] for k in ("states", "actions", "where")]
    require(states.shape == (COUNT, 2, 35, 3) and actions.shape == (COUNT, 2, 34), "Trace shape")
    require(data["frames"].shape == (COUNT, 2, 68, 64, 64), "Recording shape")
    check.validate(states.reshape(-1, 3))
    expected = np.full_like(actions, 4)
    lamps = np.repeat(original.lights(COUNT * 34, 50101, 4).reshape(COUNT, 1, 34, 8, 8), 2, 1)
    rng = np.random.default_rng(50102)
    allowed = np.argwhere(np.arange(6)[None, :] - np.arange(6)[:, None] >= 2) + 1
    for i, ((_, goal, mask), path, _, (j, a)) in enumerate(cases):
        if i % 2:
            p, q = rng.integers(1, 7, 2) + [0, 8]
        else:
            p, q = allowed[rng.integers(len(allowed))] + (8 if i % 4 else 0)
        np.testing.assert_array_equal(where[i], [p, q])
        # Find internal walls at the last point by stepping in all four directions.
        last = np.tile([path[-1][0], goal, mask], (4, 1))
        contact = np.flatnonzero(check.step(last, np.arange(4))[2])
        if len(contact):
            j, a = len(path) - 1, int(contact[0])
        cell, direction = path[j]
        np.testing.assert_array_equal(states[i, :, 0], [[cell, goal, mask]] * 2)
        forward = [direction, (1, 0, 3, 2)[direction]]
        left, right = 2 + 2*p, 2 + 2*q
        for order in range(2):
            u, v = (right, left) if order else (left, right)
            expected[i, order, u:u+2] = forward
            expected[i, order, v:v+2] = [a, a]
        for dst, src in ((left, right), (right, left)):
            lamps[i, 1, dst:dst+2] = lamps[i, 0, src:src+2]
            np.testing.assert_array_equal(data["frames"][i, 1, 2*dst:2*dst+4],
                                          data["frames"][i, 0, 2*src:2*src+4])
    np.testing.assert_array_equal(actions, expected)
    before, after = states[:, :, :-1].reshape(-1, 3), states[:, :, 1:].reshape(-1, 3)
    actual, hits, contact = check.step(before, actions.ravel())
    np.testing.assert_array_equal(actual, after)
    np.testing.assert_array_equal(states[:, :, 0], states[:, :, -1])
    require(not hits.any() and (contact.reshape(-1, 34).sum(-1) == 2).all(), "Bad wall or hit")
    moved = before[:, 0] != after[:, 0]
    require((moved.reshape(-1, 34).sum(-1) == 2).all(), "Bad motion")
    raw_actions = np.repeat(actions, 2, axis=-1)
    boards = np.stack([before, after], 1).reshape(COUNT, 2, 68, 3)
    rendered = check.render(boards.reshape(-1, 3), raw_actions.ravel(),
                            np.repeat(lamps.reshape(-1, 8, 8), 2, axis=0))
    np.testing.assert_array_equal(rendered, data["frames"].reshape(-1, 64, 64))
    labels = np.concatenate((boards, raw_actions[..., None]), -1)
    np.testing.assert_array_equal(labels, observations(data["frames"]))
    np.testing.assert_array_equal(study.truth(data), labels[:, :, 8:64])
    return labels[:, :, 8:64]


def codec(vision):
    path = vision / "vision_20000.pt"
    expected = "cd2fddedf0d075fe15c4a32ecaf30372d21817398f62ea8c8ef524b8605bae98"
    require(study.digest(path) == expected, "Different paired weights")
    m = printed_train.vision("cpu")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    require(ckpt["arm"] == "Paired" and ckpt["tick"] == 20000 and ckpt["model"] == m.cfg,
            "Expected vm451")
    m.load_state_dict(ckpt["state"])
    return m.eval().requires_grad_(False)


def original_codes(m, frames):
    offsets = np.arange(64) + np.array([[4], [1]])
    x = np.take(frames, offsets, axis=2).reshape(-1, 4, 64, 64)
    rows = [m.eye(batch.float()/255).numpy() for batch in torch.from_numpy(x).split(64)]
    return np.concatenate(rows).reshape(RECORDS, 16, 1024)


def packets(path, slots):
    dtype = np.dtype([("index", "u1", (16,)), ("values", "<f4", (slots, 1024))])
    require(path.stat().st_size == RECORDS * dtype.itemsize, "Wrong on-disk cost")
    data = np.fromfile(path, dtype=dtype)
    return data["index"].copy(), data["values"].copy()


def allocation(name, grids):
    """Independent scalar top-k, with earliest time breaking a tie."""
    if name == "Full":
        return list(range(16))
    if name == "Mean":
        return [0]*8 + [1]*8
    if name == "Time":
        return [0]*3 + [1]*3 + [2]*2 + [3]*3 + [4]*3 + [5]*2
    scores = []
    for half in np.split(grids.astype(float), 2):
        center = sum(half) / 8
        scores += [float(((g - center)**2).sum()) for g in half]
    ranked = sorted(range(16), key=scores.__getitem__, reverse=True)
    top = ranked[:4] if name == "Adaptive" else [k for k in ranked if k < 8][:2] + [
        k for k in ranked if k >= 8][:2]
    result = [0]*8 + [1]*8
    for i, k in enumerate(sorted(top), 2):
        result[k] = i
    return result


def verify_packets(name, x, ix, grids):
    rng = np.random.default_rng(50103)
    for row in range(RECORDS):
        if name == "Random":
            if row % 4 == 0:
                expected = [0]*8 + [1]*8
                for offset in (0, 8):
                    draw = np.arange(8)
                    rng.shuffle(draw)
                    for j, k in enumerate(sorted(draw[:2]), 2 + offset//4):
                        expected[k + offset] = j
        else:
            expected = allocation(name, x[row])
        require(expected == ix[row].tolist(), f"Incorrect memory assignment {name} {row}")
        for k, grid in enumerate(grids[row]):
            selected = x[row, ix[row] == k]
            require(len(selected) and np.array_equal(grid, selected.mean(0, dtype=float).astype("f4")),
                    f"Wrong average or duplicate event in {name} {row} slot {k}")


def read(out, m, name, x):
    slots = SLOTS[name]
    file = out / (name + ".bin")
    meta = json.loads((out / (name + ".json")).read_text())
    ix, z = packets(file, slots)
    require(meta["record_sha256"] == study.digest(file) and meta["bytes"] == 16 + 4096*slots,
            "Missing or corrupted memory bytes")
    if name == "Full":
        np.testing.assert_array_equal(x, z)
        require((ix == np.arange(16)).all(), "Disordered original history")
    else:
        verify_packets(name, x, ix, z)
    chunks = torch.from_numpy(z.reshape(-1, 64, 4, 4)).split(64)
    pixels = np.concatenate([np.rint(m.hand(batch).numpy()*255).clip(0, 255).astype("u1")
                             for batch in chunks])
    require(original.digest(pixels) == meta["pixels_sha256"], "Repainted pixels differ")
    labeled = observations(pixels).reshape(RECORDS, slots, 4, 4)
    times = np.arange(56) + np.resize([4, 7], RECORDS)[:, None]
    addresses = np.take_along_axis(ix, times//4, axis=1)
    restored = labeled[np.arange(RECORDS)[:, None], addresses, times % 4].reshape(COUNT, 2, 2, 56, 4)
    actual = study.read_arrays(out / (name + ".npz"))
    np.testing.assert_array_equal(actual["readings"], restored)
    sample = np.concatenate([np.arange(4*i, 4*i+4) for i in [0, 1, 96, 97, 192, 193]])
    preview = pixels.reshape(RECORDS, slots, 4, 64, 64)[sample[:, None], addresses[sample], times[sample] % 4]
    np.testing.assert_array_equal(preview, actual["clips"].reshape(preview.shape))
    print("Verified stored bytes, decoded pixels and physical readout", name, flush=True)
    return restored, ix.reshape(COUNT, 2, 2, 16)


def prerequisites(target, full):
    """Build each gate from the independently reconstructed physical targets."""
    obs = []

    def add(metric, group, correct):
        require(correct.size > 0, "Empty validation group " + group)
        obs.append(dict(metric=metric, group=group, value=float(correct.mean()), count=int(correct.size)))

    def errors(metric, label, n, value=0):
        obs.append(dict(metric=metric, group=label, value=int(value), count=int(n)))

    same = full == target[:, :, None]
    exact = same.all(-1)
    moved = target[:, :, ::2, 0] != target[:, :, 1::2, 0]
    action = target[:, :, ::2, 3]
    overlap = (target[..., 0] == target[..., 1]).reshape(COUNT, 2, 28, 2).any(-1)
    for i, label in enumerate(("aligned", "shifted")):
        both = exact[:, :, i].reshape(COUNT, 2, 28, 2).all(-1)
        for k, command in enumerate("UDLRC"):
            add("exact pair", label + "/" + command, both[action == k])
        for condition, selected in (("moved", moved), ("blocked", ~moved & (action < 4)),
                                    ("missed", action == 4), ("overlap", overlap)):
            add("exact pair", label + "/" + condition, both[selected])
        for j, obj in enumerate(("cursor", "goal", "walls", "lamp")):
            add("exact frame", label + "/" + obj, same[:, :, i, :, j])
        for phase, key in enumerate(("command", "result")):
            add("exact frame", label + "/" + key, exact[:, :, i, phase::2])
        for g, group in enumerate(("crowded", "spread")):
            for j, order in enumerate(("move-first", "wall-first")):
                add("exact clip", f"{label}/{group}/{order}", exact[g::2, j, i].all(-1))
    for g, group in enumerate(("crowded", "spread")):
        add("exact maze", group, exact[g::2].all((1, 2, 3)))
    for wrong, label in ((full[:, ::-1], "other order"), (np.tile(full[:, :, :, :2], (1, 1, 1, 28, 1)),
                                                        "copy idle")):
        all_frames = (wrong == target[:, :, None]).all((-2, -1))
        errors("exact clips", label, all_frames.size, all_frames.sum())
    _, vision = study.lab()
    historic = dict(vision.regression(Path.home() / "data/research"))
    errors("regression", "vm450 and vm451", len(historic),
           not historic["V450"]["passed"] and historic["V451"]["passed"])
    errors("mismatches", "raw simulator", COUNT*2*68)
    errors("mismatches", "second readout", COUNT*4*56)
    errors("errors", "layout and source", COUNT)
    return obs


def recount(target, pred, ix):
    """Use explicit index loops and count every reported diagnostic separately."""
    result = {}
    for offset, layout in enumerate(("crowded", "spread")):
        total = 0
        packs = {"aligned": {}, "shifted": {}}
        for i in range(offset, COUNT, 2):
            good_layout = True
            for j, label in enumerate(("aligned", "shifted")):
                row = packs[label]

                def count(name, ok):
                    record = row.setdefault(name, [0, 0])
                    record[0] += int(ok)
                    record[1] += 1

                done = True
                for k in range(2):
                    ok = pred[i, k, j] == target[i, k]
                    frames = ok.all(1)
                    valid = frames.all()
                    done &= valid
                    count("clips", valid)
                    events = []
                    times = ix[i, k, j]
                    multiplicity = np.bincount(times)
                    for t in range(56):
                        for q, column in enumerate(("cursor", "goal", "walls", "lamp")):
                            count(column, ok[t, q])
                        if target[i, k, t, 3] == 4:
                            count("false_idle", not frames[t])
                        else:
                            events.append(frames[t])
                            position = (t + (4, 7)[j]) // 4
                            count("event_preserved", multiplicity[times[position]] == 1)
                    count("event_exact", all(events))
                    for t in range(0, 56, 2):
                        old, new = target[i, k, t:t+2]
                        category = "missed" if old[3] == 4 else "blocked" if old[0] == new[0] else "moved"
                        pair = frames[t:t+2].all()
                        count(category, pair)
                        if old[0] == old[1] or new[0] == new[1]:
                            count("overlap", pair)
                count("both_orders", done)
                good_layout &= done
            total += int(good_layout)
        packs["aligned"].setdefault("overlap", [0, 0])
        packs["shifted"].setdefault("overlap", [0, 0])
        result[layout] = dict(complete=[total, COUNT//2], detail=packs)
    return result


@torch.inference_mode()
def run(mode, out, vision):
    torch.use_deterministic_algorithms(True)
    current = study.source(vision)
    if mode == "verify":
        study.verified_inputs(out, current)
    config = json.loads((out / "preflight.json").read_text())
    require(all(config[k] == v for k, v in current.items()), "Changed code, model or task")
    require(study.digest(out / "source.npz") == config["source_sha256"], "Changed probes")
    data = study.read_arrays(out / "source.npz")
    target = replay(data)
    m = codec(vision)
    x = original_codes(m, data["frames"])
    if mode == "preflight":
        full, _ = read(out, m, "Full", x)
        obs = prerequisites(target, full)
        evidence = dict(spec_sha256=current["spec_sha256"], observations=obs,
                        preflight_sha256=study.digest(out / "preflight.json"),
                        verifier=study.digest(Path(__file__)))
        study.write(out / "setup.json", evidence)
        for r in obs:
            print(r["group"], r["value"], r["count"])
        return

    summary = json.loads((out / "summary.json").read_text())
    require(summary["setup"] == study.digest(out / "setup.json"), "Different admission evidence")
    for name in SLOTS:
        answer, routes = read(out, m, name, x)
        require(recount(target, answer, routes) == summary["results"][name], "Scoring error on " + name)
    stats = summary["results"]
    n = np.array([[stats[arm][group]["complete"][0] for arm in ("Time", "Random", "Fixed", "Adaptive")]
                  for group in ("crowded", "spread")])
    gains = n[:, -1] - n[:, :3].max(1)
    status = "inconclusive"
    if min(n[:, -1]) < 72 or (gains[0] <= 0 and max(n[0, :3]) < 116):
        status = "negative"
    if min(n[:, -1]) >= 116 and gains[0] >= 29 and gains[1] >= -7:
        status = "success"
    require(summary["decision"] == status, "Different decision")
    study.write(out / "verified.json", summary)
    print("All six policies passed recount.", status)


if __name__ == "__main__":
    run(**vars(study.arguments(["preflight", "verify"])))

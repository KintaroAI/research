"""Task 00502. Recompute patch payloads, visual eligibility, routing and the complete maze counts."""
import json

import numpy as np

import cursor_memory_verify as audit
import cursor_patches as study
from cursor_check import require
from cursor_memory import digest, read_arrays, write

EXAMPLES = (0, 1, 96, 97, 192, 193)


def parse(raw, n):
    """Independent reader using named coordinate offsets instead of tiling the images."""
    require(len(raw) == 16 + n*4096, "Wrong record length")
    wire = np.frombuffer(raw, np.uint8)
    ix = wire[:16]
    require(ix.max() < n, "Invalid slot")
    frames = np.broadcast_to(wire[16:4112].reshape(64,64), (4*n,64,64)).copy()
    m = 32*(4*n-1)
    bits = (wire[4112:4112+m, None] & (1 << np.arange(8))) != 0
    frame, patch = np.nonzero(bits.reshape(4*n-1, 256))
    end = 4112 + m + 16*len(frame)
    require(end <= len(wire) and not wire[end:].any(), "Unexpected payload or padding")
    y = (patch // 16)[:, None, None]*4 + np.arange(4)[:, None]
    x = (patch % 16)[:, None, None]*4 + np.arange(4)
    replacement = wire[4112+m:end].reshape(-1,4,4)
    require((replacement != frames[0,y,x]).any((1,2)).all(), "Repeated patch")
    frames[frame[:,None,None]+1,y,x] = replacement
    return ix, frames.reshape(n,4,64,64), end


def malformed():
    """Three different packet corruptions must fail both readers."""
    good = bytes(16 + 2*4096)
    for bad in (good[1:], bytes([2]) + good[1:], good[:-1] + b"\x01"):
        for read in (parse, study.unpack):
            try:
                read(bad, 2)
            except ValueError:
                continue
            raise ValueError("Corrupted packet passed")


def round_mean(x):
    n = len(x)
    q, r = np.divmod(x.sum(axis=0, dtype=np.uint16), n)
    return (q + ((2*r > n) | ((2*r == n) & (q % 2 == 1)))).astype(np.uint8)


def original(archived):
    source = read_arrays(archived)
    target = audit.replay(source)
    coordinates = np.arange(64) + np.array([[4],[1]])
    raw = np.take(source["frames"], coordinates, axis=2).reshape(audit.RECORDS, 16, 4, 64, 64)
    overlap = (target[:, :, :, 0] == target[:, :, :, 1]).any(-1)
    require(overlap[:,0].sum() == 143 and (overlap[:,0] == overlap[:,1]).all(), "Changed overlap set")
    return target, raw


def verify_arm(out, name, x):
    n = audit.SLOTS[name]
    size = 16 + n*4096
    path = out / (name + ".bin")
    meta = json.loads((out / (name + ".json")).read_text())
    require(meta["record_sha256"] == digest(path) and meta["bytes"] == size and
            path.stat().st_size == size*audit.RECORDS and meta["slots"] == n, "Wrong artifact or byte cost")
    images = np.empty((audit.RECORDS, n, 4, 64, 64), np.uint8)
    ids = np.empty((audit.RECORDS, 16), np.uint8)
    rng, used = np.random.default_rng(50103), []
    with path.open("rb") as f:
        for j, history in enumerate(x):
            ids[j], images[j], end = parse(f.read(size), n)
            used.append(end)
            if name == "Random":
                if j % 4 == 0:
                    route = [0]*8 + [1]*8
                    for h in range(2):
                        draw = np.arange(8)
                        rng.shuffle(draw)
                        for slot, pos in enumerate(sorted(draw[:2]), 2 + 2*h):
                            route[8*h + pos] = slot
            else:
                route = audit.allocation(name, history.reshape(16, -1))
            require(ids[j].tolist() == route, f"Wrong routing for {name} record {j}")
            if name == "Full":
                require(np.array_equal(images[j], history), "Lossy direct transport")
            else:
                for k in range(n):
                    kept = history[ids[j] == k]
                    expected = kept[0] if len(kept) == 1 else round_mean(kept)
                    require(np.array_equal(images[j,k], expected), "Wrong slot content")
    require(meta["used_bytes"] == [min(used), sum(used)/len(used), max(used)], "Incorrect used length")
    seen = audit.observations(images)
    t = np.arange(56) + np.resize([4,7], audit.RECORDS)[:,None]
    slots = np.take_along_axis(ids, t//4, axis=1)
    read = seen[np.arange(audit.RECORDS)[:,None],slots,t%4].reshape(audit.COUNT,2,2,56,4)
    display = np.concatenate([np.arange(i*4,i*4+4) for i in EXAMPLES])
    clips = images[display[:,None],slots[display],t[display]%4]
    scores = read_arrays(out / (name + ".npz"))
    np.testing.assert_array_equal(read, scores["readings"])
    np.testing.assert_array_equal(clips, scores["clips"].reshape(clips.shape))
    print("Verified", name, "physical readout, route, pixels, packing and used lengths", flush=True)
    return read, ids.reshape(audit.COUNT,2,2,16)


def check_gate(out, source):
    info = study.check_setup(out, source)
    target, x = original(source)
    read, _ = verify_arm(out, "Full", x)
    expected = target[:, :, None, :, :]
    require(np.array_equal(read, np.repeat(expected, 2, axis=2)), "Physical labels changed in transport")
    obs = audit.prerequisites(target, read)
    malformed()
    for group, count in (("direct pixels", int(x.size)), ("address and size", audit.RECORDS),
                         ("corrupted records",3)):
        obs.append(dict(metric="errors", group=group, value=0, count=count))
    evidence = dict(spec_sha256=info["spec_sha256"], preflight_sha256=digest(out / "preflight.json"),
                    observations=obs)
    write(out / "setup.json", evidence)
    for row in obs:
        print(row["group"],row["value"],row["count"])


def verify(out, source):
    study.admitted(out, source)
    target, x = original(source)
    report = json.loads((out / "summary.json").read_text())
    require(report["setup"] == digest(out / "setup.json"), "Stale admission")
    overlap = (target[...,0] == target[...,1]).any((1,2))
    results = report["results"]
    for name in audit.SLOTS:
        read, ix = verify_arm(out, name, x)
        require(results[name] == audit.recount(target,read,ix), "Incorrect count for " + name)
        match = (target[:, :, None] == read).reshape(audit.COUNT,-1).all(axis=1)
        for key, mask in (("with_overlap",overlap),("without_overlap",~overlap)):
            require(report["overlap"][name][key] == [int(match[mask].sum()),int(mask.sum())],
                    "Wrong overlap breakdown")
    a,b = [results["Adaptive"][g]["complete"][0] for g in ("crowded","spread")]
    c,d = [max(results[r][g]["complete"][0] for r in ("Time","Random","Fixed"))
           for g in ("crowded","spread")]
    expected = "inconclusive"
    if a < 72 or b < 72 or (a <= c < 116):
        expected = "negative"
    if min(a,b) >= 116 and a-c >= 29 and d-b <= 7:
        expected = "success"
    require(expected == report["decision"], "Incorrect conclusion")
    write(out / "verified.json", report)
    print("Verified", expected)


if __name__ == "__main__":
    args = study.arguments(["preflight", "verify"])
    (check_gate if args.mode == "preflight" else verify)(args.out, args.source)

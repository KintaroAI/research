"""Task 00504. Independent archive parser, causal question addresses, charges and scoring."""
import json
from struct import iter_unpack
import zlib

import numpy as np

from cursor_check import require
import cursor_flash_verify as light
import cursor_index as study
from cursor_memory import digest, read_arrays, read_frames, write
import cursor_memory_verify as audit
import cursor_patches_verify as packets

ARMS = ("Full", "Zlib", "Stream", "Index")
N = audit.RECORDS
PROBES = {"all": slice(12), "point": slice(8), "command": 8, "address": 9, "bar": 10, "cell": 11}


def split(data, count):
    loc = [i for i, in iter_unpack("<I", data[:4*(count+1)])]
    require(len(loc) == count+1 and loc[-1] == len(data) and loc[0] == 4*(count+1)
            and all(a < b for a, b in zip(loc, loc[1:])), "Bad archive boundaries")
    for a, b in zip(loc, loc[1:]):
        yield data[a:b]


def parse(raw, arm):
    """Recover direct slots by coordinate, or reconstruct a patch/time incidence table."""
    if arm == "Full":
        ids, slots, n = packets.parse(raw.ljust(65552, b"\0"), 16)
        require(n == len(raw) and ids.tolist() == list(range(16)), "Full accounting")
        return slots.reshape(64, 64, 64), None, dict(route=16, anchor=4096, masks=2016, literals=n-6128)
    if arm == "Zlib":
        s = zlib.decompress(raw)
        require(len(s) == 262144 and zlib.compress(s, 6) == raw, "Zlib integrity")
        return np.frombuffer(s, "u1").reshape(64, 64, 64), None, dict(deflate_stream=len(raw))
    indexed = arm == "Index"
    require(indexed or arm == "Stream", "Unknown reader")
    cursor = 512 if indexed else 0
    expanded = np.zeros((64, 256), dtype=np.int32)
    names, clocks = [], []

    def word(p):
        require(p+2 <= len(raw), "Truncated field")
        return raw[p]+256*raw[p+1]

    for address in range(256):
        header = word(address*2 if indexed else cursor)
        if not indexed:
            cursor += 2
        tag = header & 32767
        count = 0
        if header & 32768:
            require(cursor < len(raw), "Truncated count")
            if indexed:
                require(3*tag == cursor-512, "Incorrect offset")
                tag = word(cursor+1)
            count = raw[cursor]
            require(0 < count < 64, "Bad count")
            cursor += 3 if indexed else 1
        end = cursor+3*count
        require(end <= len(raw), "Invalid change extent")
        changes = raw[cursor:end]
        ticks = list(changes[::3])
        values = [tag]+[a+256*b for a,b in zip(changes[1::3], changes[2::3], strict=True)]
        require(ticks == sorted(set(ticks)) and all(0 < t < 64 for t in ticks)
                and all(i != j for i,j in zip(values, values[1:])), "Bad chronology")
        clocks.append(ticks)
        names.extend(values)
        expanded[:, address] = np.repeat(values, np.diff([0, *ticks, 64]))
        cursor = end
    count = len(set(names))
    require(list(dict.fromkeys(names)) == list(range(count)) and cursor+count*16 == len(raw),
            "Missing dictionary value")
    require(len({raw[i:i+16] for i in range(cursor, len(raw), 16)}) == count, "Duplicate dictionary value")
    data = np.frombuffer(raw[cursor:], "u1").reshape(count, 4, 4)
    grid = data[count-1-expanded].reshape(64, 16, 16, 4, 4)
    result = grid.transpose(0, 1, 3, 2, 4).reshape(64, 64, 64)
    return result, clocks, dict(directory_or_initials=512, changes_and_headers=cursor-512, dictionary=16*count)


def requests(i):
    rng = np.random.default_rng(5040000+i)
    probes = [divmod(int(rng.integers(16384)), 256) for _ in range(8)]
    times = [int(rng.integers(56))+4+3*(i%2) for _ in range(4)]
    spot = int(rng.integers(2, 14))
    cell = int(rng.integers(36))
    y, x = divmod(cell, 6)
    block = np.arange(256).reshape(16, 16)
    loc = [block[1:3, 2:14], [spot], block[0, 2:14], block[4+2*y:6+2*y, 2+2*x:4+2*x]]
    return [(t, (j,)) for t,j in probes]+[(t, tuple(np.ravel(v).tolist())) for t,v in zip(times, loc, strict=True)]


def tile(movie, t, j):
    r, c = divmod(j, 16)
    return movie[t, r*4:r*4+4, c*4:c*4+4].tobytes()


def depth(k, width):
    """Count comparisons needed to resolve one of width possible runs by binary splits."""
    n = 0
    while width > 1:
        size = width//2
        if k >= size:
            k -= size
            width -= size
        else:
            width = size
        n+=1
    return n


def cost(arm, size, clocks, movie, t, ids, pieces):
    if arm == "Zlib":
        return 8+size
    if arm == "Full":
        count = 9+16*len(ids)
        if t:
            start = 32*(t-1)+min(ids)//8
            last = 32*(t-1)+max(ids)//8
            count += last-start+1
            if any(tile(movie, 0, j) != item for j,item in zip(ids, pieces, strict=True)):
                count += min(start, 2015-last)
        return count
    count = 8+16*len(set(pieces))
    if arm == "Stream":
        count += max(ids)+1+sum(bool(changes) for changes in clocks[:max(ids)+1])
    for j in ids:
        n = len(clocks[j])
        k = sum(a <= t for a in clocks[j])
        count += depth(k, n+1)
        count += (5 if n else 2) if arm == "Index" else (2 if k else 1)
    return count


def inspect_one(raw, arm, i, src, answers, touched):
    images, clocks, parts = parse(raw, arm)
    require(np.array_equal(images, src), "Pixel mismatch")
    transcript, work = [], []
    for t, ids in requests(i):
        pixels = [tile(src, t, patch) for patch in ids]
        transcript.extend(pixels)
        work.append(cost(arm, len(raw), clocks, src, t, ids, pixels))
    require(answers.tobytes() == b"".join(transcript) and touched.tolist() == work,
            f"Wrong late answers or cost for row {i} of {arm}")
    return parts


def malformed():
    x = np.zeros((64, 64, 64), "u1")
    x[8, :4, :4] = 77
    for reader in (parse, study.codec.decode):
        raw = study.codec.encode(x, "Index")
        def changed(i, byte):
            return raw[:i]+bytes([byte])+raw[i+1:]
        for bad in (changed(0, 1), changed(512, 0), changed(518, 8), raw[:-1]):
            try:
                reader(bad, "Index")
            except ValueError:
                continue
            raise ValueError("Damaged record accepted")


def scored(fields):
    full = fields.reshape(288, 2, 2, 64, 4)
    return np.stack((full[:, :, 0, 4:60], full[:, :, 1, 7:63]), axis=2)


def pilot(x, truth, active):
    ids = [4*m+i for m in packets.EXAMPLES for i in range(4)]
    lights = np.stack([active[i//4, 4-3*(i%2):68-3*(i%2)] for i in ids])
    for arm in ARMS:
        data = study.codec.bundle([study.codec.encode(x[i], arm) for i in ids])
        req = [study.questions(i) for i in ids]
        a, costs, _ = study.lookup(data, arm, req)
        for j, raw in enumerate(split(data, len(ids))):
            np.testing.assert_array_equal(study.codec.decode(raw, arm), x[ids[j]])
            inspect_one(raw, arm, ids[j], x[ids[j]], a[j], costs[j])
        study.check_late(a, req, truth[ids], lights)


def check_gate(out, source):
    info = study.check_setup(out, source)
    data, clean = packets.original(source)
    expected = audit.observations(clean).reshape(N, 64, 4)
    evidence = []
    packets.malformed()
    malformed()
    for label in light.CONDITIONS:
        active = light.schedule(288, label)
        x = light.overlay(clean, active).reshape(N, 64, 64, 64)
        encoded = (out / label / "Full.bin").read_bytes()
        for raw, y in zip(split(encoded, N), x, strict=True):
            require(np.array_equal(parse(raw, "Full")[0], y), "V488 payload mismatch")
        labels = audit.observations(x)
        np.testing.assert_array_equal(labels, expected)
        for batch, truth in zip(np.split(x, 24), np.split(labels, 24), strict=True):
            np.testing.assert_array_equal(read_frames(batch), truth)
        raw_labels = scored(labels)
        np.testing.assert_array_equal(raw_labels, np.repeat(data[:, :, None], 2, axis=2))
        pilot(x, labels, active)
        obs = audit.prerequisites(data, raw_labels)
        for group, n in (("direct pixels", x.size), ("address and size", N), ("corrupted records", 3),
                         ("all physical labels", N*64), ("overlay", N), ("pilot pixels", 96*64**3),
                         ("pilot questions", 96*12)):
            obs.append(dict(metric="errors", group=group, value=0, count=n))
        if label != "Clean":
            event = data[:, 0, :, 3][active[:, 8:64]]
            for g, mask in (("event", event < 4), ("idle", event == 4)):
                obs.append(dict(metric="flashed frames", group=g, count=event.size, value=int(mask.sum())))
        evidence += [dict(item, group=label+"/"+item["group"]) for item in obs]
        print(label, "Full and pilot checks passed", flush=True)
        del x
    evidence.append(dict(metric="errors", group="index corruption", value=0, count=4))
    write(out / "setup.json", dict(spec_sha256=info["spec_sha256"], observations=evidence,
                                    preflight_sha256=digest(out / "preflight.json")))
    study.admitted(out, source)


def late_stats(labels, active):
    rows = dict(commands=[0]*5, address_on=0, bar_on=0, cells=[0]*5)
    for i, trace in enumerate(labels):
        (a,_), (b,_), (c,_), (d,loc) = requests(i)[8:]
        start = (4, 1)[i%2]
        rows["commands"][int(trace[a, 3])]+=1
        rows["address_on"]+=int(active[i//4, b+start])
        rows["bar_on"]+=int(active[i//4, c+start])
        y, x = divmod(loc[0], 16)
        slot = 6*((y-4)//2)+(x-2)//2
        cursor, goal, blocks = trace[d, :3].tolist()
        value = 4 if blocks & (1 << slot) else int(slot == cursor)+2*(slot == goal)
        rows["cells"][value]+=1
    return rows


def scan_stats(scan, x, active):
    stats = {}
    for i in range(len(x)):
        y = (4, 7)[i%2]
        blocks = x[i, y:y+56, :12, 8:56].reshape(56, 3, 4, 12, 4).swapaxes(2, 3)
        np.testing.assert_array_equal(scan[i, :, :384], blocks[:, 1:].reshape(56, 384))
        np.testing.assert_array_equal(scan[i, :, 384:], blocks[:, 0].reshape(56, 192))
    for j, name in enumerate(("aligned", "shifted")):
        got = (scan[j::2, :, 384:] == 255).all(2)
        wanted = np.repeat(active[:, 8:64], 2, axis=0)
        np.testing.assert_array_equal(got, wanted)
        bursts = 0
        for row in got:
            bursts+=int((row & ~np.r_[False, row[:-1]]).sum())
        stats[name] = dict(commands=got.size, lit=int(got.sum()), dark=int((~got).sum()),
                           intact=bursts, false=int((got & ~wanted).sum()))
    return stats


def metrics(folder, arm, record, x, physical, known_late, active):
    data = folder / (arm+".bin")
    path = folder / (arm+".npz")
    stamp = json.loads((folder / (arm+".json")).read_text())
    require(digest(data) == record["sha256"] == stamp["sha256"]
            and digest(path) == record["audit_sha256"], "Changed archive or trace")
    require(all(np.isfinite(t) and t>0 for t in record["seconds"].values())
            and all(record["seconds"][k] == stamp[k] for k in ("build", "write")), "Timing integrity")
    saved = read_arrays(path)
    np.testing.assert_array_equal(saved["fields"], physical)
    require(saved["answers"].shape == (N, 784) and saved["touched"].shape == (N, 12), "Questions")
    lengths, totals = [], {}
    for i, raw in enumerate(split(data.read_bytes(), N)):
        counts = inspect_one(raw, arm, i, x[i], saved["answers"][i], saved["touched"][i])
        lengths.append(len(raw))
        for key, val in counts.items():
            totals[key] = totals.get(key, 0)+val
    require(record["component_bytes"] == totals and sum(totals.values()) == sum(lengths)
            and record["directory_bytes"] == 4*(N+1) and data.stat().st_size == sum(lengths)+4*(N+1)
            and record["file_bytes"] == data.stat().st_size and record["exact_pixels"] == N*64**3,
            "Stored byte counts")
    require(record["payload"] == dict(minimum=min(lengths), mean=sum(lengths)/N, maximum=max(lengths))
            and record["peak_record"] == max(lengths[0]+8, max(lengths[1:])+4), "Size distribution")
    late = known_late.copy()
    if arm == "Index":
        late["timeline"] = scan_stats(saved["scan"], x, active)
    require(late == record["late"], "Late object or flash count")
    for k, cols in PROBES.items():
        y = saved["touched"][:, cols].ravel()
        row = record["touch"][k]
        require(row["count"] == len(y) and row["maximum"] == max(y)
                and row["mean"] == int(y.sum())/len(y), "Touch totals")
        np.testing.assert_allclose([row["median"], row["p95"]], np.quantile(y, [.5, .95]), atol=1e-10, rtol=0)
    return lengths, saved["touched"]


def assess(lengths, reads):
    diffs = [a-b-4-4*(i == 0) for i, (a,b) in enumerate(zip(lengths["Full"], lengths["Index"], strict=True))]
    outcomes = {}
    passed = min(diffs)>0
    for arm in ("Stream", "Full", "Zlib"):
        outcomes[arm] = {}
        for key, columns in PROBES.items():
            a, b = [reads[k][:, columns].ravel() for k in (arm, "Index")]
            gap = int(a.sum())-int(b.sum())
            outcomes[arm][key] = dict(mean_saved=gap/len(a), fewer=int((b<a).sum()),
                                      equal=int((b==a).sum()), more=int((b>a).sum()))
            if key in ("point", "all"):
                passed &= gap>0
    return dict(smaller=sum(d>0 for d in diffs), minimum_saved=min(diffs), reads=outcomes), passed


def verify(out, source):
    study.admitted(out, source)
    report = json.loads((out / "summary.json").read_text())
    require(report["setup"] == digest(out / "setup.json") and report["peak_rss_mib"]>0, "Stale report")
    require(report["scale"] == dict(raw_per_record=262144, raw_point=16, index_static=26,
                                     index_point_bound=35), "Scale references")
    target, clean = packets.original(source)
    fields = audit.observations(clean).reshape(N, 64, 4)
    route = np.broadcast_to(np.arange(16), (288, 2, 2, 16))
    reference = audit.recount(target, scored(fields), route)
    for label in light.CONDITIONS:
        active = light.schedule(288, label)
        x = light.overlay(clean, active).reshape(N, 64, 64, 64)
        late = late_stats(fields, active)
        lengths, reads = {}, {}
        for arm in ARMS:
            row = report["results"][label][arm]
            require(row["physical"] == reference, "Physical counts")
            lengths[arm], reads[arm] = metrics(out/label, arm, row, x, fields, late, active)
            print(label, arm, "pixels, controls, questions, coverage and bytes checked", flush=True)
        require(reads["Index"][:, :8].max() <= 35, "Point bound")
        comparison, passed = assess(lengths, reads)
        require(report["comparisons"][label] == comparison, "Comparison totals")
        if label == "Paired":
            decision = "success" if passed else "negative"
        del x
    require(report["decision"] == decision, "Wrong verdict")
    write(out / "verified.json", report)
    print("Verified", decision)


if __name__ == "__main__":
    args = study.patch.arguments(("preflight", "verify"))
    (check_gate if args.mode == "preflight" else verify)(args.out, args.source)

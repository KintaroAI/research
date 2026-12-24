"""Task 00417. Verify the exact vm-00401 prefix, the extended stream and all training clocks."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import longthird_inputs as source
import tencontest_check as audit
from tencontest_check import require
import thirdworld_check as prior

END = 1_000_000
ORDER = ("Discs", "A", "Breakout")
SAVES = tuple(sorted({*prior.SAVES, *range(120000, 960001, 60000),
                      476000, 478000, *range(978000, END+1, 2000)}))
FULL = (0, 4000, 6000, 60000, 960000, 996000, END)


def authenticated(root, files, name):
    path = root/name
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == files.get(name),
                f"Different from vm-00401: {name}")
    return path


def motion(visits, data, old):
    """Reconstruct the opening image of every surviving visit, including replacement draws."""
    from world import make_config, make_world

    for field in ("env", "open_seeds", "open_histories", "history_ticks", "retained_matches"):
        require(data[field] == old[field], f"Changed motion settings: {field}")
    pending = np.arange(len(visits))
    for draw, batch in enumerate(data["batches"]):
        seed = 417+draw
        require(len(pending) and batch["visits"] == pending.tolist() and batch["seed"] == seed
                and seed not in data["open_seeds"], "Wrong motion batch")
        config = make_config(data["env"], auto_reset=True)
        initial = make_world(len(pending), config, seed=seed).observe()["image"][..., 0]
        keep = np.ones(len(pending), bool)
        for i, tick, case in batch["rejected_matches"]:
            require(0 <= i < len(pending) and 0 <= tick <= 1976 and 0 <= case < 1024,
                    "Invalid rejected input")
            keep[i] = False
        require(np.array_equal(visits[pending[keep], 0], initial[keep]), "Wrong motion visit")
        pending = pending[~keep]
    require(not len(pending), "Missing motion visits")


def stream(out, previous, files):
    import shift_check as letters
    from tencontest_inputs import overlaps
    from tencontest_verify import histories

    original = json.loads(authenticated(previous, files, "stream/inputs.json").read_text())
    meta = json.loads((out/"stream/inputs.json").read_text())
    frames = np.load(out/"stream/frames.npy", mmap_mode="r", allow_pickle=False)
    require(frames.shape == (END, 64, 64) and frames.dtype == np.uint8 and frames.flags.c_contiguous
            and meta["ticks"] == END and meta["visits"] == 500 and meta["visit_ticks"] == 2000
            and meta["order"] == list(ORDER), "Wrong stream layout")
    digest = hashlib.sha256(frames).hexdigest()
    require(meta["sha256"] == digest and meta["previous_manifest"] == source.MANIFEST
            and meta["prefix"] == original and original["sha256"] == source.PREFIX
            == hashlib.sha256(frames[:60000]).hexdigest(), "Changed tape or vm-00401 prefix")
    info = json.loads((out/"Mixed/info.json").read_text())
    model = json.loads(authenticated(previous, files, "Mixed/info.json").read_text())["model"]
    expected = dict(n=3, seed=41501, active=2, period=16, model=model, lr=3e-5, steps=list(SAVES),
                    frames_sha256=digest, base_sha256=audit.VISION)
    for k, v in expected.items():
        require(info[k] == v, f"Wrong training configuration: {k}")

    suffix = meta["suffix"]
    require(suffix["first_tick"] == 60001 and suffix["visits"] == 470
            and suffix["A"] == dict(original["A"], first=20040, boards=628),
            "Wrong continuation schedule")
    visits = frames.reshape(500, 2000, 64, 64)
    for offset, world in ((30, "Discs"), (32, "Breakout")):
        motion(visits[offset::3], suffix[world], original[world])
    for visit, images in enumerate(visits[1::3]):
        for index, board in enumerate(images.reshape(4, 500, 64, 64)):
            number = 20000+4*visit+index
            require(np.array_equal(board, letters.pixels(letters.episode(number, 1))),
                    f"Changed A board {number}")
    # Scan one continuous stream to include mixed windows and off-stride origins.
    clips = np.concatenate([h for _, h in histories()])
    require(clips.shape == (2944, 24, 64, 64)
            and not overlaps(np.asarray(frames)[None], clips), "Matched an open input")
    print("Verified 500 visits, 668 boards and open input exclusion over all 999977 windows",
          flush=True)
    return frames


def array_prefix(current, archived, name):
    """Compare bytes as well as shapes and dtypes, including the sign of zero."""
    require(set(current) == set(archived), f"Changed fields in {name}")
    for key in archived:
        old = archived[key]
        new = current[key][:len(old)]
        require(new.dtype == old.dtype and new.shape == old.shape
                and np.array_equal(new.view(np.uint8), old.view(np.uint8)),
                f"Different vm-00401 prefix in {name}/{key}")


def prefix(out, previous, files, calibration, log, samples):
    # Check each repeated file directly against its authenticated vm-00401 file hash.
    authenticated(out, files, "parents.json")
    rows = set()
    for tick in prior.SAVES:
        path = authenticated(out, files, f"Mixed/state_{tick}.json")
        state = json.loads(path.read_text())
        if tick == 0:
            require(tuple(state["weights"]) == prior.INITIAL, "Incorrect startup weights")
        for kind in ("weights", "moments"):
            rows.update(f"Mixed/{kind}/{k}.npy" for k in state[kind] or [])
    for name in sorted(rows):
        authenticated(out, files, name)
    progress = authenticated(previous, files, "Mixed/progress.jsonl").read_bytes()
    require((out/"Mixed/progress.jsonl").read_bytes().startswith(progress), "Changed progress prefix")
    for name, values in (("calibration", calibration), ("training", log), ("samples", samples)):
        path = authenticated(previous, files, f"Mixed/{name}.npz")
        with np.load(path, allow_pickle=False) as archive:
            array_prefix(values, archive, name)
    print("Matched vm-00401 initialization, 14 snapshots,", len(rows),
          "weight/moment files, calibration, full trace and 718 sampled trios", flush=True)


def sample_indices(origins):
    return np.array([i for i, t in enumerate(origins)
                     if ((i % 10 == 0 or not 160 <= t % 2000 < 1952) if t < 60000 else
                         (i % 47 == 0 or 474000 <= t < 480000 or t >= 978000))], np.int64)


def sample_costs(samples, log, frames):
    expected = sample_indices(log["origin"])
    indices = audit.array(samples, "indices", expected.shape, np.int64)
    np.testing.assert_array_equal(indices, expected, strict=True)
    pixels = audit.array(samples, "pixels", (len(indices), 3, 8, 64, 64), np.uint8)
    recorded = np.sqrt(np.column_stack((log["errors"], log["mean"])).astype(float))
    for i, prediction in zip(indices, pixels, strict=True):
        t = log["origin"][i]
        residual = (prediction.astype(float)-frames[t:t+8])/255
        errors = np.r_[np.square(residual).mean((1, 2, 3)), np.square(residual[:2].mean(0)).mean()]
        require(np.max(abs(recorded[i]-np.sqrt(errors))) <= .5/255+1e-6,
                f"Wrong recorded forecast at {t}")
    return dict(zip(indices.tolist(), pixels, strict=True))


def trace(out, previous):
    files = source.verify_previous(previous)
    frames = stream(out, previous, files)
    folder = out/"Mixed"

    def read(name):
        with np.load(folder/f"{name}.npz", allow_pickle=False) as data:
            return dict(data)

    calibration, log, samples = map(read, ("calibration", "training", "samples"))
    prefix(out, previous, files, calibration, log, samples)
    with patch.multiple(audit, MODELS=3, END=END, WORLDS=ORDER):
        first = audit.calibration(calibration, frames[24:32])
        times, pairs, wins, flips = audit.contests(log, first, end=END)
        writes = audit.assignments(log, times, pairs, end=END)
        totals = audit.visits(folder, times, pairs, writes)
        rows, idle = audit.checkpoints(folder, times, pairs, writes, saves=SAVES, full=FULL)
    log["samples"] = sample_costs(samples, log, frames)
    require(len(log["samples"]) == 3681 and len(times) == 62498 and writes.size == 1999938
            and prior.trio(log) == wins, "Wrong number of events")
    print("Verified", len(times), "contests,", wins, "admissions,", flips, "rank changes,",
          len(log["samples"]), "sampled trios and", writes.size, "private updates")
    print("Updates by final target", totals, "unique rows", rows, "idle checks", idle, flush=True)
    return frames, calibration, log


def replay(pair, active, tape, start, stop, log):
    """The sole outsider can be recovered from the active pair at every issue."""
    import tencontest as train
    import tencontest_grad as grad

    route = train.Contest(3)
    route.active = active
    with patch.multiple(grad, PREFIX=END, SPAN=192):
        grad.segment(pair, route, tape, start, stop, log)
    return route.active


def gradients(folder, vision, frames, calibration, log):
    import torch
    import tencontest as train
    import tencontest_grad as grad

    # Includes independent CPU initialization, calibration, and a 500-tick
    # ordinary AdamW comparison matching the saved first Breakout weights.
    prior.gradients(folder, vision, frames, calibration, log)
    codec = train.shared_vision.load("cuda", folder=vision)
    frozen = {k: x.cpu().clone() for k, x in codec.state_dict().items()}
    template = train.C.L.Model(codec.cfg).predictor.eval().requires_grad_(False).cuda()
    with patch.object(grad, "MODELS", 3):
        for start, stop in ((60000, 60192), (960000, 960192), (996000, END)):
            bank = train.M.Bank(template, 3, 2)
            pair = train.Pair(codec, template, bank, graph=True)
            active = grad.snapshot(folder, start, bank, restore=True)
            tape = torch.from_numpy(frames[start-31:stop].copy()).cuda()
            after = replay(pair, active, tape, start, stop, log)
            if stop == END:
                require(grad.snapshot(folder, END, bank) == after, "Different terminal pair")
            del pair, bank
    train.check_base(codec, frozen)
    print("Reproduced the final 4000 updates per seat, all terminal rows, moments and clocks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "previous"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    frames, calibration, log = trace(args.out, args.previous)
    import torch
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        gradients(args.out/"Mixed", args.vision, frames, calibration, log)


if __name__ == "__main__":
    main()

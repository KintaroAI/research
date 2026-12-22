"""Task 00346. Verify frozen-teacher rehearsal on a pooled buffered return."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import mse_loss

import absence_check as A
import bound_check as B
import buffer_check as H
import competition_check as C
import contest_check as J
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import return_check as R
import synapse_check as Y
import transition_check as T
import vectors_check as V
import veto_check as Q
import writer_check as W

ARMS = ("Raw", "Roll")
CLIPS = "4e830d4b712cd8ee6c9b74bb655ae15fe7abf5b5422bc8f9ca5342f07f63cc39"
PAST = "534765eaa9288cbb3702ee89b98b1fb6ecd71b92ca51f748b3b746bda951d437"
TRACE = "cfaa36feb01e51604ff1da9fde91f88b12e986d609d9b5e1846ed49c91ecccf3"
BLOCKS = "f3c95a2d762d3e8c84e2ec98c67c18063d43467ffbd6ff208aeb8bd21d4eb61d"


def reference(previous, buffer, prefix, end, ticks):
    """The unchanged Three arm defines both the update schedule and the score comparator."""
    record = E.archived(previous/"Three"/"selection.npz", H.SELECT["Three"])
    writes = Q.writes(prefix, record["chosen"][:end], 3)
    trace = E.archived(buffer/"training.npz", TRACE)
    np.testing.assert_array_equal(writes, trace["chosen"][:end], strict=True)
    blocks = E.archived(buffer/"blocks.npz", BLOCKS)
    hashes = {int(t): h for t, h in zip(blocks["tick"], blocks["sha256"], strict=True) if t <= end}
    require(set(hashes) == set(H.ledger(writes, 3)["tick"]), "Three timing changed")
    scores = {str(t): json.loads((buffer/f"score_{t}.json").read_text()) for t in ticks}
    expected = {6000: "00270aae1b02017c25ac4f74100d71618c26065ca54efdff475efb7ced0b3ba2",
                48000: "fe1c38f925d0c46975a13648eec4cb5377788eec39c1620e876cfc7fb4ff0782"}
    require(hashlib.sha256(json.dumps(scores, sort_keys=True).encode()).hexdigest() == expected[end],
            "Three scores changed")
    return record, writes, trace["losses"][:end], hashes, scores


def trace(folder, source, parent, previous, ticks, movie, writes):
    expected = dict(arm=folder.name, source=source, source_arm=parent.name, seed=342, block=H.BLOCK,
                    saves=list(ticks), resume_sha256=A.digest(parent/"48000.npz"),
                    private=15808, shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Wrong settings")
    require(A.digest(folder/"selection.npz") == A.digest(previous/"Three"/"selection.npz"),
            "Expected unmodified pooled proposals and lookups")
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong update fields")
        raw = hashlib.sha256(movie[:len(writes)+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        costs = f["losses"]
    require(costs.shape == (len(writes), 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[writes == 3] == -1).all() and (costs[writes < 3] >= 0).all(), "Bad update losses")
    return costs, info["device"]


def draw_ticks(writes):
    """Count applied updates regardless of their later rollback."""
    return (np.flatnonzero(writes == 2)[7::8]+1).astype(np.int64)


def dreams(folder, writes, costs, ref_losses):
    with np.load(folder/"dreams.npz") as f:
        data = dict(f)
    require(set(data) == {"tick", "loss", "rms", "sha256"}, "Unexpected dream fields")
    tick = draw_ticks(writes)
    np.testing.assert_array_equal(data["tick"], tick, strict=True)
    n = len(tick)
    losses, rms, digests = (data[k] for k in ("loss", "rms", "sha256"))
    require(losses.shape == (n, 2) and losses.dtype == np.float32 and (losses >= 0).all()
            and np.isfinite(losses).all() and rms.dtype == np.float64 and rms.shape == (n,)
            and np.isfinite(rms).all() and (rms > 0).all() and digests.shape == (n, 32)
            and digests.dtype == np.uint8 and len(np.unique(digests, axis=0)) == n, "Invalid draws")
    np.testing.assert_array_equal(costs[:tick[0]], ref_losses[:tick[0]], strict=True)
    return data


def temporal_rms(z):
    return float(np.sqrt(np.square(np.diff(z.astype(np.float64), axis=1)).mean()))


def pooled(clips, chosen, begin):
    starts = begin+np.flatnonzero(chosen[begin:] == 2)
    require(len(starts) > 0, "Missing survivor updates")
    z = clips[starts[:, None]+4*np.arange(6)]
    planes = z.reshape(-1, *z.shape[2:])
    return dict(mean=planes.mean(0, dtype=np.float64).astype(np.float32),
                std=planes.std(0, dtype=np.float64).astype(np.float32),
                count=np.int64(len(planes))), temporal_rms(z)


def calibration(out, start, opening, ids):
    checkpoint = E.archived(start/"Steady"/"240000.npz", J.PRIOR)
    np.testing.assert_array_equal(checkpoint["indices"], ids, strict=True)
    chosen = E.archived(start/"Steady"/"training.npz", PAST)["chosen"]
    clips = Q.arrays(start, {"clips": CLIPS})["clips"]
    stats, rms = pooled(clips, chosen, 216000)
    require(stats["count"] == 3577*6, "Wrong number of observed planes")
    stats["teacher"] = checkpoint["values"][2]
    np.testing.assert_array_equal(stats["teacher"], opening[0][2], strict=True)
    with np.load(out/"stats.npz") as f:
        require(set(f) == set(stats), "Unexpected generator state")
        for k, x in stats.items():
            np.testing.assert_array_equal(x, f[k], strict=True, err_msg=k)
    data = json.loads((out/"calibration.json").read_text())
    require(set(data) == {"interplane_rms"}, "Unexpected calibration diagnostic")
    np.testing.assert_allclose(data["interplane_rms"], rms, atol=1e-12, rtol=1e-12)
    return stats, rms


def latent(net, z):
    return z[:, -1:]+net.ahead_block(z)


@torch.no_grad()
def generate(teacher, arm, stats, index, device):
    require(arm in ARMS, "Unknown rollout")
    z = np.random.default_rng([346, index]).standard_normal((1, 6, 64, 4, 4), dtype=np.float32)
    z = torch.from_numpy(z*stats["std"]+stats["mean"]).to(device)
    for _ in range(3 if arm == "Roll" else 0):
        z = torch.cat((z[:, 2:], latent(teacher, z)), 1)
    return z, latent(teacher, z)


@torch.no_grad()
def regenerate(codec, net, base, ids, stats, arm, data):
    """Independently hash every generated history and target. Keep only the replay prefix."""
    # Mirror the execution buffer used in training. On CUDA the parameter
    # flags can affect numerical dispatch even inside no_grad.
    teacher = copy.deepcopy(net).requires_grad_(True)
    params = base["weights"].index_copy(0, torch.from_numpy(ids), torch.from_numpy(stats["teacher"]))
    torch.nn.utils.vector_to_parameters(params.cuda(), teacher.parameters())
    prefix, preview = {}, []
    rms, digests = [], []
    for i, t in enumerate(data["tick"]):
        z, y = generate(teacher, arm, stats, i, "cuda")
        x = z.cpu().numpy()
        h = hashlib.sha256(x.tobytes()+y.cpu().numpy().tobytes())
        digests.append(np.frombuffer(h.digest(), np.uint8))
        rms.append(temporal_rms(x))
        if t <= 1000:
            prefix[int(t)] = (z, y, data["loss"][i])
        if i < 8:
            codes = (*z.split(2, dim=1), y)
            frames = torch.cat([codec.paint(planes) for planes in codes], 1)
            preview.append(frames[0].mul(255).round().clamp(0, 255).byte().cpu().numpy())
    np.testing.assert_array_equal(np.stack(digests), data["sha256"], strict=True)
    np.testing.assert_allclose(rms, data["rms"], rtol=1e-12, atol=1e-12)
    return prefix, np.stack(preview)


def objective(codec, net, batch, example):
    current = latent(net, codec.codes(batch[:, :24]))
    target = batch[:, 24:]
    code = mse_loss(current, codec.codes(target))
    pixel = mse_loss(codec.paint(current), target.float()/255)
    loss = code+pixel
    if example is not None:
        z, future, expected = example
        prediction = latent(net, z)
        aux_code = mse_loss(prediction, future)
        aux_pixel = mse_loss(codec.paint(prediction), codec.paint(future))
        found = torch.stack((aux_code, aux_pixel)).detach().cpu().numpy()
        np.testing.assert_array_equal(found, expected, strict=True)
        loss = loss+(aux_code+aux_pixel)
    return loss, torch.stack((code, pixel)).detach()


def replay_run(codec, net, base, ids, start, frames, lo, prefix, stops):
    """One ordinary AdamW step for the summed objectives on an uninterrupted run."""
    model = copy.deepcopy(net).requires_grad_(True)
    original = base["weights"].cuda()
    pos = torch.from_numpy(ids).cuda()
    values, moments, step = start
    full = original.index_copy(0, pos, torch.from_numpy(values).cuda())
    torch.nn.utils.vector_to_parameters(full, model.parameters())
    m = base["moments"].cuda().index_copy(1, pos, torch.from_numpy(moments).cuda())
    optimizer = torch.optim.AdamW(model.parameters(), lr=A.LR, weight_decay=0., fused=True, capturable=True)
    offset = 0
    for p in model.parameters():
        end = offset+p.numel()
        a, b = m[:, offset:end]
        optimizer.state[p] = dict(step=torch.tensor(float(step), device="cuda"),
                                  exp_avg=a.view_as(p).contiguous(), exp_avg_sq=b.view_as(p).contiguous())
        offset = end
    require(offset == len(original), "Wrong parameter count")
    movie = torch.from_numpy(frames[None]).cuda()
    trajectory, costs = {}, []
    for j in range(len(frames)-31):
        t = lo+j+1
        loss, current = objective(codec, model, movie[:, j:j+32], prefix.get(t))
        costs.append(current)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            private = torch.nn.utils.parameters_to_vector(model.parameters())[pos]
            restored = original.index_copy(0, pos, private)
            torch.nn.utils.vector_to_parameters(restored, model.parameters())
            if t in stops:
                state = optimizer.state
                require(all(state[p]["step"].item() == step+j+1 for p in model.parameters()), "Wrong clock")
                parts = [torch.cat([state[p][k].reshape(-1) for p in model.parameters()])[pos]
                         for k in ("exp_avg", "exp_avg_sq")]
                trajectory[t] = private.cpu().numpy(), torch.stack(parts).cpu().numpy(), np.int64(step+j+1)
    return trajectory, torch.stack(costs).cpu().numpy()


def replay_prefix(codec, net, base, ids, initial, movie, writes, costs, saved, hashes, prefix):
    times = (500, 1000)
    trajectory = {}
    visible, slow, pending = saved
    for a, b, j in H.spans(writes[:1000], 3):
        prior = H.ledger(writes[:a], 3)["confirmed"][j]
        start = H.row(initial, j) if prior is None else trajectory[prior]
        stops = set(range(a+H.BLOCK, b+1, H.BLOCK)) | {b} | {t for t in times if a < t <= b}
        states, losses = replay_run(codec, net, base, ids, start, movie[a:b+31].copy(), a, prefix, stops)
        np.testing.assert_array_equal(losses, costs[a:b], strict=True)
        require(set(states) == stops, "Replay missed an endpoint")
        for t in stops & hashes.keys():
            np.testing.assert_array_equal(H.digest(*states[t]), hashes[t], strict=True)
        trajectory.update(states)
    for t in times:
        p = H.ledger(writes[:t], 3)
        for j, when in enumerate(p["confirmed"]):
            expected = H.row(initial, j) if when is None else trajectory[when]
            T.equal_state(H.row(slow[t], j), expected)
            T.equal_state(H.row(visible[t], j), trajectory[t] if j == p["active"] else expected)
        if p["pending"] is not None:
            T.equal_state(pending[t], trajectory[p["pending"]])


def fidelity(report, data, writes):
    status = H.ledger(writes, 3)["status"][data["tick"]-1]
    losses, rms = data["loss"], data["rms"]
    report.update(draws=len(status), fate=H.counts(status), rms=float(np.sqrt(np.square(rms).mean())),
                  mean_rms=float(rms.mean()), loss=losses.mean(0, dtype=np.float64).tolist(),
                  first=data["loss"][0].tolist(), last=data["loss"][-1].tolist())


def decision(reports, baseline, ticks):
    proceed = any(reports[a]["proceed"] for a in ARMS)
    require(ticks[-1] == 6000 or proceed, "Both treatments missed the screen")
    late = [str(t) for t in ticks if t >= 24000]
    averages = {}
    if late:
        require(len(late) == 7, "Incomplete late comparison")
        rows = {a: v["rows"] for a, v in reports.items()}
        for a, table in dict(rows, Three=baseline).items():
            averages[a] = {k: float(np.mean([table[t]["Key"]["pct"][k] for t in late]))
                           for k in table[late[0]]["Key"]["pct"]}
    for arm in ARMS:
        delta = {other: {k: averages[arm][k]-v for k, v in row.items()}
                 for other, row in averages.items() if arm != other}
        protected = bool(delta) and reports[arm]["sustained"] and gain(delta["Three"], 2)
        reports[arm].update(delta=delta, advance=protected)
    protected = any(r["advance"] for r in reports.values())
    rollout = reports["Roll"]["advance"] and gain(reports["Roll"]["delta"]["Raw"], 1)
    return dict(arms=reports, end=ticks[-1], proceed=proceed, means=averages,
                protected=protected, rollout=rollout, advance=rollout)


def gain(delta, margin):
    return delta["Discs"] >= margin and min(delta["A"], delta["poison"]) >= -1


def audit(out, previous, buffer, three, four, start, vision, discs, letter, workers, replay, arms):
    require(workers > 0 and sorted(arms) == sorted(ARMS), "Expected both teacher arms")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with np.load(out/arms[0]/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, 48000), "Unexpected horizon")
    ticks = tuple(t for t in R.SAVES if t <= end)
    for name in ("policy.json", "letter_keys.npy"):
        require(A.digest(previous/name) == A.digest(out/name) == A.digest(buffer/name), f"Changed {name}")
    policy = R.policy(out, three)
    folders = dict(Three=three/policy["source_arm"], Four=four/"Spare")
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial, old = R.resume(folders, ids)
    opening = initial["Three"]
    record, writes, ref_losses, ref_hashes, original = reference(
        previous, buffer/"Three", old["Three"]["chosen"], end, ticks)
    ref = H.snapshots(buffer/"Three", ticks, ids, opening, writes, ref_hashes)
    stats, real_rms = calibration(out, start, opening, ids)
    movie = Q.arrays(previous, {"frames": H.MOVIE})["frames"]
    labels = E.archived(previous/"stream.npz", H.STREAM)["labels"]
    np.testing.assert_array_equal(movie[:31], Q.arrays(letter, {"frames": Y.MOVIE})["frames"][-31:],
                                  strict=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
    visible, devices, draws = {}, {}, {}
    for arm in arms:
        folder = out/arm
        costs, devices[arm] = trace(folder, source, folders["Three"], previous, ticks, movie, writes)
        hashes = H.blocks(folder, writes, 3)
        saved = H.snapshots(folder, ticks, ids, opening, writes, hashes)
        J.untouched(saved, ref, hashes, ref_hashes, costs, ref_losses, writes, ticks)
        visible[arm] = saved[0]
        draws[arm] = dreams(folder, writes, costs, ref_losses)
        preview = np.load(folder/"preview.npy")
        require(preview.shape == (8, 32, 64, 64) and preview.dtype == np.uint8, "Preview format")
        print(arm, "Verified teacher, statistics, clocks, promotions, D and E against Three", flush=True)
        if replay:
            prefix, expected = regenerate(codec, net, base, ids, stats, arm, draws[arm])
            np.testing.assert_array_equal(preview, expected, strict=True)
            print(arm, "Recomputed every teacher context, target hash and all previews", flush=True)
            replay_prefix(codec, net, base, ids, opening, movie, writes, costs, saved, hashes, prefix)
            print(arm, "Independent summed-loss replay matched through 1000", flush=True)
    require(len(set(devices.values())) == 1, "Different devices")
    histories, etruth = C.questions(C.substitution())
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    decoded = R.predictions(out, dict.fromkeys(arms, folders["Three"]), model, base, ids, visible,
                            ticks, histories, workers)
    result = {}
    for arm in arms:
        rows = B.readings(out/arm, ticks, visible[arm], record, decoded, truth)
        require(rows["0"] == original["0"], "Opening predictions changed")
        for t, reading in rows.items():
            for k in ("D", "E", "both", "replacement", "reverse"):
                require(reading["Key"][k] == original[t]["Key"][k], f"Different D or E scores at {t}")
        report = H.summarize(rows, visible[arm], record, writes, labels, ticks)
        report.update(proceed=rows["6000"]["passed"])
        fidelity(report, draws[arm], writes)
        result[arm] = report
    summary = decision(result, original, ticks)
    summary.update(device=devices[arms[0]], policy=policy, block=H.BLOCK, real_rms=real_rms,
                   planes=int(stats["count"]), generator_bytes=sum(x.nbytes for x in stats.values()),
                   teacher_bytes=stats["teacher"].nbytes, statistics_bytes=stats["mean"].nbytes*2)
    archive(out/"summary.json", summary, False)
    print("Continue, protective, rollout", summary["proceed"], summary["protected"], summary["rollout"],
          summary["means"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "buffer", "three", "four", "start", "vision", "discs", "letter"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    audit(**vars(parser.parse_args()))

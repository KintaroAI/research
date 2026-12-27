"""Independent check of decoded forecasts, individual labels and matched changes in vm482.

Use the separate vm241 grid generator, direct pixel sums for integer disc shifts
and a CPU replay of the displayed histories and a non-displayed sample per probe.
"""
import json

import numpy as np
import torch

import boardvision_verify
import cross_check
import folio_check
import latent_wm
import shared_vision
import shift_check
from vision_drift import arguments, digest, sources, require

TICKS = (500, 3000, 20000)
SOURCES = ("forecast", "optical", "still")
SEEDS = [1001, 3001, 3002, 3003]


def wiring():
    names = {"Original": (0,0)}
    for t in TICKS:
        names[f"Encoder{t}"] = t,0
        names[f"Decoder{t}"] = 0,t
        names[f"Both{t}"] = t,t
    return names


@torch.inference_mode()
def replay(data, out, world, history, future, cfg):
    old = shared_vision.load("cpu", folder=data/"exp_00222")
    vision = {0: old}
    for t in TICKS:
        new = shared_vision.load("cpu", folder=data/"exp_00222")
        boardvision_verify.weights(data/"exp_00437/Clean", "Clean", t, new)
        vision[t] = new
    state = torch.load(data/"exp_00241/Run/960000.pt", map_location="cpu", weights_only=True)
    require(cfg["predictor_sha256"] == digest(state["weights"].numpy()), "Predictor digest")
    net = latent_wm.Model(old.cfg).predictor.eval()
    torch.nn.utils.vector_to_parameters(state["weights"], net.parameters())
    idx = np.arange(4)*(32 if world == "A" else 256)
    end = 6 if world == "A" else 7
    with np.load(out/"pixels/examples.npz") as f:
        np.testing.assert_array_equal(f[world+"_history"], history[idx])
        np.testing.assert_array_equal(f[world+"_future"], future[idx])
    selected = np.r_[idx, idx+(6*128+31 if world == "A" else 255)]

    def codes(eye, frames):
        clips = torch.from_numpy(frames[selected]).float().reshape(-1,4,64,64)/255
        return eye(clips).reshape(len(selected),-1,64,4,4)

    worst = 0
    for name, (i,j) in wiring().items():
        eye, hand = vision[i].eye, vision[j].hand
        past = codes(eye, history)
        predicted = net.ahead_block(past)+past[:,5:6]
        sequences = predicted, codes(eye, future), past[:,5:6]
        with np.load(out/"pixels"/f"{world}_{name}.npz") as saved:
            for source, latents in zip(SOURCES, sequences, strict=True):
                pixels = hand(latents.flatten(0,1)).reshape(len(selected), -1, 64, 64)
                trial = (255*pixels).round().clamp(0,255).short().numpy()
                stored = saved[source]
                require(stored.shape == (len(history),64,64) and stored.dtype == np.uint8, "Archive shape")
                frame = -1 if source == "still" else end
                worst = max(worst, int(np.abs(trial[:,frame]-stored[selected]).max()))
                if source != "still":
                    sample = saved[source+"_samples"]
                    worst = max(worst, int(np.abs(trial[:4]-sample).max()))
                    np.testing.assert_array_equal(stored[idx], sample[:,end])
                if name == "Original" and source != "still":
                    suffix = "forecast_960000" if source == "forecast" else "optical"
                    with np.load(data/"exp_00241/Run"/f"{world}_{suffix}.npz") as archive:
                        delta = np.abs(archive["pixels"].reshape(-1,8,64,64)[:,end].astype(np.int16)-stored)
                    parity = cfg["original"][world][source]
                    require(delta.max() == parity["max_difference"] <= 1 and
                            (delta != 0).sum() == parity["differing"], "Reference mismatch")
    require(worst <= 1, f"CPU replay differs by {worst} gray levels")
    print(world, "checked all displayed frames and eight endpoints per source, max CPU gap", worst,
          flush=True)


def letters(images):
    ids, clear = folio_check.read_pixels(images[:,None], np.broadcast_to(np.arange(16),(896,1,16)))
    truth = shift_check.IDS[np.roll(shift_check.grids(), 1, axis=1)]
    hit = ids.reshape(7,128,16) == truth
    return dict(hit=hit, clear=hit & clear.reshape(7,128,16))


def direct(frames, item, reach=8):
    """Sum pixel gains directly over each shifted outline, without FFT or fitted labels."""
    x = frames.astype(np.int16)
    gain = (np.abs(x-item["B"].astype(np.int16))-np.abs(x-int(item["paint"])))*item["paintable"]
    shifts = np.arange(-reach, reach+1)
    dy, dx = np.repeat(shifts, len(shifts)), np.tile(shifts, len(shifts))
    distance2 = dx**2 + dy**2
    peaks = np.zeros((len(x),len(dx)), np.int32)
    # Vectorize each sparse pixel list over the possible shifts of that shape.
    for k, shape in enumerate(item["shape"]):
        y0, x0 = np.nonzero(shape)
        xx = (dx[:,None]+x0) % 64
        yy = (dy[:,None]+y0) % 64
        peaks[k] = gain[k,yy,xx].sum(axis=1)
    best = peaks.max(1)
    hit = (best > 0) & (peaks[:,distance2 <= 4].max(1) == best)
    if item["kind"] == "poison":
        return dict(poison=hit, poison_missing=best <= 0)
    close = peaks >= best[:,None]-150
    sx = (close*dx).sum(1)
    sy = (close*dy).sum(1)
    centre = (best > 0) & (sx*sx + sy*sy <= 4*close.sum(1)**2)
    py, px = np.indices((64,64)) + .5
    xdist = np.abs(px-item["pos"][:,0,None,None])
    ydist = np.abs(py-item["pos"][:,1,None,None])
    radius2 = np.minimum(xdist,64-xdist)**2 + np.minimum(ydist,64-ydist)**2
    near = radius2 <= (item["rad"]+reach)[:,None,None]**2
    area = ((gain > 0)&near).sum((1,2))/item["shape"].sum((1,2))
    return dict(hit=hit, missing=best <= 0, centre=centre, area=area)


def motion(images, objects):
    records = []
    for block, items in zip(np.split(images,4), objects, strict=True):
        values = {}
        for item in items:
            for k, column in direct(block,item).items():
                values.setdefault(k,[]).append(column)
        records.append({k:np.column_stack(columns) for k,columns in values.items()})
    return {k:np.vstack([r[k] for r in records]) for k in records[0]}


def metrics(signals, base):
    hit = signals["hit"]
    joint = (base.astype(np.int8)*2 + hit).ravel()
    table = dict(zip(("neither","gained","lost","both"), np.bincount(joint, minlength=4)))
    result = dict(n=hit.size,hits=hit.sum(),paired=table)
    if hit.ndim == 3:
        result.update(clear=signals["clear"].sum(),pages=(hit.sum(-1)==16).sum(),
                      by_age=[x.sum() for x in hit], by_recording=[x.sum() for x in np.split(hit,4,axis=1)])
    else:
        result.update(by_recording=[x.sum() for x in np.split(hit,4)], area_mean=signals["area"].mean())
        for k in ("missing","poison","poison_missing","centre"):
            result[k] = signals[k].sum()
    return result


def check(data, out, world, obs, read, cfg, report):
    history, future = obs
    replay(data, out, world, history, future, cfg)
    refs = {}
    with np.load(out/"outcomes.npz") as outcomes:
        for arm in wiring():
            record = report["arms"][arm]
            with np.load(out/"pixels"/f"{world}_{arm}.npz") as archive:
                for kind in SOURCES:
                    evidence = read(archive[kind])
                    if arm == "Original":
                        refs[kind] = evidence["hit"]
                    for k, values in evidence.items():
                        np.testing.assert_array_equal(values, outcomes[f"{world}_{arm}_{kind}_{k}"], strict=True)
                    require(metrics(evidence,refs[kind]) == record[kind], f"Wrong {world} {arm} {kind} counts")
            comparison = report["comparisons"][arm]
            a, b = (int(refs[k].sum())-record[k]["hits"] for k in ("forecast", "optical"))
            large = a/refs["forecast"].size >= .1
            retained = b/refs["optical"].size <= .02
            require(comparison == dict(forecast_loss=a, optical_loss=b, substantial=large,
                                       recognition_preserved=retained, separated=large and retained),
                    "Wrong gate")
            print(world,arm,"recounted",flush=True)
    require(report["primary"] == report["comparisons"]["Both20000"], "Wrong primary comparison")
    for name, pixels in (("copy",history[:,-1]), ("actual",future[:,6 if world=="A" else 7])):
        require(metrics(read(pixels),refs["forecast"]) == report["controls"][name], "Control mismatch")


def verify(out, data):
    sources(data)
    report = json.loads((out/"summary.json").read_text())
    cfg = json.loads((out/"config.json").read_text())
    require(cfg["arms"] == {key:list(v) for key,v in wiring().items()} and cfg["probes"] == SEEDS,
            "Setup mismatch")
    letters_input = cross_check.letters("A")[:2]
    pages = tuple(shift_check.pixels(x.reshape(-1, n,16)) for x,n in zip(letters_input,(24,8), strict=True))
    check(data, out, "A", pages, letters, cfg, report["A"])
    histories, futures, objects = [], [], []
    for seed, exam in zip(SEEDS, cross_check.recordings(), strict=True):
        require(exam.seed == seed, "Unexpected recording")
        e, t = exam.regular()
        histories.append(exam.frames[e[:,None], t[:,None]+np.arange(-23,1)])
        futures.append(exam.frames[e[:,None], t[:,None]+np.arange(1,9)])
        objects.append(exam.things(e,t+8))
    discs = np.vstack(histories), np.vstack(futures)
    check(data, out, "Discs", discs, lambda images: motion(images, objects), cfg, report["Discs"])
    print("Verified 32 sets of 14,336 glyphs and 4,096 objects, paired changes and criteria.")


if __name__ == "__main__":
    verify(*arguments())

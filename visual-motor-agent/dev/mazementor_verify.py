"""Task 479. Independent CPU check of live play, paired labels, both predictors and probes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import eight_verify as check
import livemaze_verify as prior
from paired_check import readout
from pairedbase import initial
from priming_audit import require
from ratecontrol_check import exact, manifest, verified


CONTROL = "57250cf2b64a44a85ba1442fef7a352b2a12d25ecfd54a74e60bf7135bf6bf13"
ARMS = ("Student", "Teacher")
N = 12000
WIDTH = 2699200


def vector(x, name):
    require(x.shape == (WIDTH,) and x.dtype == np.float32 and np.isfinite(x).all(), name)
    return x


def weights(out, tick):
    return tuple(vector(np.load(out/arm/f"demo/weights/{1000000+tick}.npy", allow_pickle=False),
                        arm) for arm in ARMS)


def optimizer(out, tick):
    state = check.load(out/f"demo/optimizer/{tick}.npz")
    for k in ("weights", "teacher", "m", "v"):
        vector(state[k], "Optimizer "+k)
    exact(state["steps"], np.array(999984+tick-16, dtype=np.int64), "Adam clock")
    require((state["v"] >= 0).all(), "Negative Adam variance")
    return state["weights"], state["teacher"]


def training(out, data, film):
    work = check.load(out/"learning.npz")
    labels = readout(np.zeros(N, bool), data["hit"] | data["timeout"])
    exact(work["valid"], labels, "Grounded target prefixes")
    exact(work["ticks"], np.array([17, 18, 22, 500, 516, 3000, 6000, 11500, 12000]), "Audit times")
    for tick, images in zip(work["ticks"], work["windows"], strict=True):
        exact(images, film[2*tick-10:2*tick+23], "Paired training input")
    for name in ("losses", "disagreement"):
        x = work[name]
        require(x.shape == (N-16, 2) and x.dtype == np.float32 and np.isfinite(x).all()
                and (x >= 0).all(), "Invalid "+name)
    require(work["disagreement"][0].max() < 1e-10, "Different initial forecasts")
    for arm, state, saved in zip(ARMS, optimizer(out, N), weights(out, N), strict=True):
        exact(state, saved, "Final "+arm)
    return work


def objective(student, teacher, target, valid):
    """Only real observations are censored. The teacher covers both whole forecasts."""
    mask = np.asarray(valid, bool)
    full = mask.reshape(2, 2, 4).all(-1)
    code = (student[0]-target[0])[full]
    latent = np.mean(code**2) if len(code) else 0.
    residual = ((student[1]-target[1])**2).mean((-2, -1))
    weights = mask.astype(float)
    weights[:, 0] *= 4
    pixel = np.average(residual, weights=weights)
    disagreement = [np.mean((s-t)**2) for s, t in zip(student, teacher, strict=True)]
    return [latent, pixel], disagreement


def paired_loss(codec, net, pair, clip, valid):
    x = torch.from_numpy(np.stack((clip[:32], clip[1:])))
    history = codec.codes(x[:, :24])
    target = x[:, 24:]
    observed = (codec.codes(target).numpy(), target.numpy()/255.)

    def predict(w):
        torch.nn.utils.vector_to_parameters(torch.from_numpy(w), net.parameters())
        codes = history[:, -1:] + net.ahead_block(history)
        return codes.numpy(), codec.paint(codes).numpy()

    return objective(predict(pair[0]), predict(pair[1]), observed, valid)


def forecasts(out, vision, data, film, work):
    """Checkpoint t can only supply the next decision and the next update."""
    codec, net = initial(vision, "cpu")
    for t in (16, 500, 516, 3000, 6000, 11500):
        pair = optimizer(out, t) if t in (516, 11500) else weights(out, 0 if t == 16 else t)
        inputs = np.stack((film[2*t:2*t+24], film[2*t+1:2*t+25]))
        forecast, _ = check.predict(codec, net, pair[0], inputs)
        images = np.stack((data["policy"][t], data["outcome"][t]))
        check.close_pixels(forecast[:, 0], images, "Student")
        j = t-16
        terms = paired_loss(codec, net, pair, film[2*t-8:2*t+25], work["valid"][j])
        saved = np.stack((work["losses"][j], work["disagreement"][j]))
        # GPU convolutions and CPU reductions differ slightly even on the vm463 controls.
        np.testing.assert_allclose(terms, saved, atol=2e-6, rtol=.003, err_msg=f"Decision {t+1}")
    print("Recomputed paired supervision and full teacher disagreement at six updates", flush=True)


def streak(data):
    a = data["actions"]
    changes = np.flatnonzero(a[1:] != a[:-1])+1
    j = int(changes[-1]) if len(changes) else 0
    sums = np.sort(check.read(data["policy"]), axis=1)
    gap = sums[:, -1]-sums[:, -2]
    hit = np.flatnonzero(data["hit"])
    return dict(final_action=("Up", "Down", "Left", "Right", "Click")[a[-1]], first_in_run=j+1,
                length=len(a)-j, ties=int(np.count_nonzero(gap == 0)), min_margin=int(gap[j:].min()),
                last_hit=int(hit[-1])+1 if len(hit) else 0)


def compare(left, right):
    """Use only whole games completed by both actors, including timeouts."""
    size = min(len(left[2]), len(right[2]))
    return dict(games=size,
                solved=prior.paired(left[0][:size], right[0][:size]),
                shortest=prior.paired(left[1][:size], right[1][:size]),
                decisions=[int(a[2][size-1]) if size else 0 for a in (left, right)])


def onset(control, student, *, frozen=False):
    """The first weight update happens after the first seventeen predictions."""
    for key, x in control.items():
        if x.ndim:
            reference = x[:17]
            current = student[key][:17]
            if frozen and key in ("policy", "outcome"):
                # vm463's frozen predictor has the documented one-level rounding differences.
                delta = np.abs(current.astype(np.int16)-reference)
                require(delta.max() <= 1 and delta.mean() < .001, "Forecast differs before updates")
            else:
                exact(current, reference, "Pre-update "+key)
    diff = np.flatnonzero(control["actions"] != student["actions"])
    return int(diff[0])+1 if len(diff) else None


@torch.inference_mode()
def verify(out, control, first, parent, vision):
    old = manifest(control, CONTROL)
    starts = check.load(verified(control, old, "mazes.npz"))
    previous = json.loads(verified(control, old, "summary.json").read_text())
    config = json.loads(verified(control, old, "config.json").read_text())
    config.update(control=CONTROL, ema=.0001, penalty=.571546)
    require(config == json.loads((out/"config.json").read_text()), "Changed vm463 configuration")
    omitted = prior.live.excluded(first, parent)
    distance, spans = prior.validate(starts, omitted)
    original = prior.live.inherited(parent)["weights"]
    for arm, saved in zip(ARMS, weights(out, 0), strict=True):
        exact(saved, original, arm+" initialization")
    report = json.loads((out/"summary.json").read_text())
    require(report["held"]["Learn"] == previous["held"], "Changed vm463 fixed test counts")
    student = check.load(out/"Student.npz")
    games, differences = {}, {}
    for arm in ("Student", "Frozen", "Learn"):
        data = student if arm == "Student" else check.load(verified(control, old, arm+".npz"))
        require(data["actions"].shape == (N,), "Wrong duration")
        film, wall = prior.reconstruct(starts, data)
        stats, games[arm] = prior.readings(data, wall, distance, spans)
        require(stats == report["played"][arm], "Live summary mismatch "+arm)
        require(streak(data) == report["streak"][arm], "Closing run or margin mismatch "+arm)
        if arm == "Student":
            work = training(out, data, film)
            forecasts(out, vision, data, film, work)
        else:
            require(stats == previous["played"][arm], "Changed vm463 outcomes")
            differences[arm] = onset(data, student, frozen=arm == "Frozen")
        print(arm, "verified games, history hashes and live counts", flush=True)
        del film, data
    require(differences == report["first_difference"], "Different policy onset")
    paired = {k: compare(games[k], games["Student"]) for k in ("Frozen", "Learn")}
    require(paired == report["paired"], "Shared completed maze counts")
    for arm in ARMS:
        prior.verify_held(out/arm, vision, parent, report["held"][arm])
        print(arm, "verified five fixed tests and vm453 baseline", flush=True)
    print("Verified both control prefixes and all common completed maze counts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "control", "first", "parent", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    verify(**vars(parser.parse_args()))

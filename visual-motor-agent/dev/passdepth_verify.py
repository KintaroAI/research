"""Task 00458. Check added training noise and depth, followed by unmodified feedback."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import boardvision_verify as vision_audit
import cmdtexture_verify as probe
import cursor_check
from cursor_check import array, require
import manyblocks_verify as boards
from ratecontrol_check import exact, manifest, verified
import shared_vision
import twopass_verify as prior
import visionloop_verify as loop

BASELINE = "32b40e53e9cd9bb77220ddf980d5441031ecb8334865ea27a4ebc1915e81bc2e"
DEPTH = {"Noisy": 2, "Ten": 10}


def check_losses(arm, terms, combined, original):
    array(terms, (len(combined), DEPTH[arm]), np.float32, "loss terms")
    require(np.isfinite(terms).all() and (terms >= 0).all(), "Invalid loss term")
    if arm == "Noisy":
        prior.losses(terms, combined, original[0])
    else:
        exact(terms[0, :2], original, "first two training costs")
        # Float32 reduction order for ten terms can differ between the CPU and GPU.
        np.testing.assert_allclose(combined, terms.mean(1, dtype=np.float64), rtol=5e-7, atol=0)


def check_noise(first, noise, second, scale):
    """Compare the actual sampled second inputs to perturbations of rounded reconstructions."""
    require(np.isfinite(noise).all(), "Nonfinite added noise")
    expected = np.rint(first+noise).clip(0, 255).astype(np.uint8)
    exact(second, expected, "second input after rounding and clipping")
    require(not noise[scale == 0].any(), "Nonzero noise at zero scale")
    use = scale > 0
    if not use.any():
        return
    z = noise[use].reshape(int(use.sum()), -1)/scale[use, None]
    # More than 16,000 independent pixels per sample. Test the realized noise,
    # not the clipped pixel residuals, against each clip's prescribed scale.
    require((np.abs(z.mean(1)) < .05).all() and (np.abs(z.std(1)-1) < .05).all(),
            "Sampled noise differs from the assigned scale")


def noisy_audit(out, ticks):
    with np.load(out/"second.npz", allow_pickle=False) as f:
        scale = np.random.default_rng(45801).integers(26, size=(prior.END, 48), dtype=np.uint8)
        exact(f["sigma"], scale, "second noise schedule")
        shape = (len(ticks), 48, 4, 64, 64)
        noise = array(f["noise"], shape, np.float32, "sampled second noise")
        first = array(f["first"], shape, np.uint8, "sampled first prediction")
        second = array(f["second"], shape, np.uint8, "sampled second input")
        check_noise(first, noise, second, scale[ticks-1])
    print("Matched all second noise scales and", len(ticks)*48, "sampled second inputs.", flush=True)
    return first[0], second[0]


@torch.inference_mode()
def replay_terms(model, inputs, clean, passes, noisy=None):
    """Recompute the first batch. For Noisy, use the independently checked noisy bytes."""
    y = torch.as_tensor(clean).double()/255
    image = torch.as_tensor(inputs)
    terms = []
    for i in range(passes):
        prediction = model.paint(model.codes(image))
        error = prediction.double()-y
        pixel = (error.square()*(1+8*y)).mean()
        edges = sum(torch.diff(error, dim=d).square().mean() for d in (-1, -2))/2
        terms.append(float(pixel+edges))
        image = (prediction*255).round().clamp(0, 255).byte()
        if i == 0 and noisy is not None:
            first, second = noisy
            difference = np.abs(image.numpy().astype(np.int16)-first)
            require(difference.max() <= 1, "First CPU reconstruction differs")
            image = torch.as_tensor(second)
    return np.array(terms)


def training(out, arm, baseline, files, model):
    for key in ("schedule.npz", "audit.npz"):
        verified(baseline, files, key)
        verified(out, files, key)
    boards.schedule(out, cursor_check.trials()[0][:180, :2])
    info = json.loads((out/"training.json").read_text())
    old = json.loads(verified(baseline, files, "training.json").read_text())
    expected = dict(old, arms=[arm], passes=DEPTH[arm], noise_seed=45803 if arm == "Noisy" else None,
                    scale_seed=45801 if arm == "Noisy" else None)
    require(old["arms"] == ["Twice"] and info == expected, "Unexpected training configuration")
    original = np.load(verified(baseline, files, "Twice/terms.npy"), allow_pickle=False)[0]
    terms = np.load(out/"terms.npy", allow_pickle=False)
    losses = array(np.load(out/"losses.npy", allow_pickle=False), (prior.END,), np.float32, "losses")
    check_losses(arm, terms, losses, original)
    with np.load(out/"audit.npz", allow_pickle=False) as f:
        noisy = noisy_audit(out, f["ticks"]) if arm == "Noisy" else None
        cpu = replay_terms(model, f["inputs"][0], f["target"][0], DEPTH[arm], noisy)
    # Rounding differences can compound through longer chains. Report every term
    # and test the first two against CPU arithmetic as in vm442.
    np.testing.assert_allclose(terms[0, :2], cpu[:2], rtol=0, atol=.0002)
    print("First-batch absolute loss differences on CPU by pass", np.abs(cpu-terms[0]), flush=True)
    for tick in boards.TICKS:
        vision_audit.weights(out, arm, tick, model)
    boards.check_optimizer(out, model)
    print(arm, "matched training schedule and audit files, initial costs, all", prior.END,
          "loss means, checkpoints and Adam state checks.", flush=True)


def check_decisions(summary, display, decisions):
    """Use the audited paired counts to distinguish strict gains from a tie."""
    row = summary["decision"][display]
    numerical, useful, matches = True, True, True
    for sigma, tests in decisions.items():
        control, manual = tests["Control"], tests["Filter"]
        counts = summary["paired"]["Control"][display][sigma]["uninterrupted"]
        expected = dict(control, improved=control["gain"] > 0, uninterrupted=counts["win"] > counts["loss"])
        loop.compare(row["conditions"][sigma], expected, f"{display} vs Twice")
        numerical &= expected["improved"]
        useful &= expected["improved"] and expected["uninterrupted"] and expected["commands"]
        matches &= manual["gain"] >= 0 and manual["uninterrupted"]
    loop.compare(row, dict(numerical=numerical, useful=useful, matches_filter=matches), "decision")


def verify(out, arm, baseline, filtered, vision):
    folder = out/arm
    files = manifest(baseline, BASELINE)
    references = dict(Control=(baseline, files), Filter=(filtered, manifest(filtered, prior.FILTER)))
    for root, hashes in references.values():
        verified(root, hashes, "samples.npz")
        verified(folder, hashes, "samples.npz")
    with np.load(folder/"samples.npz", allow_pickle=False) as f:
        samples = dict(f)
    model = shared_vision.load("cpu", folder=vision)
    training(folder, arm, baseline, files, model)
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "Trainable evaluation")
    require(not (folder/"feed").exists(), "Unexpected filtered inputs")
    summary = json.loads((folder/"summary.json").read_text())
    failures = json.loads((folder/"failures.json").read_text())
    loop.compare(summary, dict(number=443, training_arm=arm, threshold=114.375), "metadata")
    checks = []
    for display in probe.ARMS:
        decisions = {str(s): prior.run_arm(folder, references, samples, display, str(s),
                                           model, summary, failures, checks) for s in probe.SIGMAS}
        if display != "Off":
            check_decisions(summary, display, decisions)
    print(arm, "replayed", 22*len(checks), "one-step CPU samples. Worst pixel and batch MAE",
          *np.max(checks, axis=0), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(DEPTH), required=True)
    for key in ("out", "baseline", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--filter", dest="filtered", type=Path, required=True)
    verify(**vars(parser.parse_args()))

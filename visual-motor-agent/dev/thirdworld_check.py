"""Task 00416. Independent audit of the reordered tape, two-seat contest and optimizers."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import newcomer_check as previous
import tencontest_check as audit
from tencontest_check import require

ORDER = ("Discs", "A", "Breakout")
END = 60000
SAVES = (0, 4000, 4500, 5000, *range(6000, END+1, 6000))
FULL = (0, 4000, 6000, END)
ORIGINAL = "49b753c81086cff1bb233de12595acc485de86e2565362315784c2820a576a28"
# vm-00241 Run at 972k, vm-00243 Reverse at 12k, vm-00400 New before any training.
INITIAL = (
    "94426198b0cffe60a58e3e0147c24f4e5ea16274f3175707a016ddbd20f5480e",
    "c42761749c3c97ee3f27fe001efea8c354ab924ab903ef1ac0e07d8b978b1bc2",
    "aed100e61bfc0b3fd76920f6d2c23acf92520d2038d787e943fdf6406bc04c17",
)


def reordered_digest(visits):
    """Read the recorded visits back in vm-00400 order without changing the tape."""
    require(len(visits) % 3 == 0, "Partial world cycle")
    digest = hashlib.sha256()
    for start in range(0, len(visits), 3):
        for offset in (0, 2, 1):
            digest.update(visits[start+offset])
    return digest.hexdigest()


def trio(log):
    """With one outsider every contest must see all three IDs, in the correct roles."""
    ids = log["ids"]
    require(np.all(np.sort(ids, axis=1) == [0, 1, 2]), "Wrong three-model contest")
    errors = log["errors"]
    admit = errors[:, 2] < np.maximum(errors[:, 0], errors[:, 1])
    chosen = (log["after"] == ids[:, 2:3]).any(1)
    require(np.array_equal(admit, chosen), "Challenger did not win strictly")
    return int(chosen.sum())


def trace(out):
    # Scope the old verifier's bank, vision metadata and independent queue audit to
    # this run. Check all three initial digests, including New, before the replay.
    folder = out/"Mixed"
    state = json.loads((folder/"state_0.json").read_text())
    require(tuple(state["weights"]) == INITIAL, "Wrong P1, P2 or New startup row")
    with patch.multiple(previous, N=3, SAVES=SAVES, FULL=FULL, PARENTS=INITIAL), \
            patch.object(audit, "WORLDS", ORDER):
        frames, calibration, log = previous.trace(out)
    meta = json.loads((out/"stream/inputs.json").read_text())
    actual = reordered_digest(frames.reshape(30, 2000, 64, 64))
    require(meta["original"] == actual == ORIGINAL, "Changed visits relative to vm-00400")
    require(len(log["samples"]) == 718, "Changed sample count")
    admissions = trio(log)
    print("Matched the vm-00400 visits and verified the sole outsider at every trial.",
          admissions, "strict wins", flush=True)
    return frames, calibration, log


def checkpoint(folder, tick, bank, active):
    """The 4500 save contains weights and clocks but omits moments."""
    state = json.loads((folder/f"state_{tick}.json").read_text())
    hashes = [hashlib.sha256(row).hexdigest() for row in bank.rows[:, 0].cpu().numpy()]
    require(state["weights"] == hashes and state["active"] == active
            and state["steps"] == bank.steps.cpu().tolist(), f"Replayed state differs at {tick}")


def replay(pair, active, tape, start, stop, log):
    """Reconstruct all challengers from the surviving pair. The queue always has length one."""
    import tencontest
    import tencontest_grad as grad

    contest = tencontest.Contest(3)
    contest.active = active
    # The original audit follows archived challengers outside its prefix. Here all
    # challengers can be regenerated independently, even from a restored state.
    with patch.multiple(grad, PREFIX=END, SPAN=stop-start):
        grad.segment(pair, contest, tape, start, stop, log)
    return contest.active


def gradients(folder, vision, frames, calibration, log):
    import torch
    import tencontest as train
    import tencontest_grad as grad

    codec = train.shared_vision.load("cuda", folder=vision)
    frozen = {k: x.cpu().clone() for k, x in codec.state_dict().items()}
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(41501).get_state())
        template = train.C.L.Model(codec.cfg).predictor.eval().requires_grad_(False)
    require(hashlib.sha256(train.M.flat(template.parameters()).numpy()).hexdigest() == INITIAL[-1],
            "New does not match the CPU initialization")
    template.cuda()
    for start, stop in ((0, 192), (4000, 4500), (6000, 6192)):
        bank = train.M.Bank(template, 3, 2)
        pair = train.Pair(codec, template, bank, graph=True)
        with patch.object(grad, "MODELS", 3):
            active = grad.snapshot(folder, start, bank, restore=True)
        # Include exactly the 31 preceding frames, even at the first Breakout visit.
        tape = torch.from_numpy(frames[max(0, start-31):stop].copy()).cuda()
        if start == 0:
            require(not active and not bank.steps.any() and not bank.rows[:, 1:].any(),
                    "Expected empty private optimizers")
            opening = pair.issue(tape[None, :24], [0, 1, 2])
            np.testing.assert_array_equal(opening.cpu().numpy(), calibration["pixels"], strict=True)
            costs = train.errors(opening, tape[None, 24:32])
            np.testing.assert_array_equal(costs, calibration["errors"], strict=True)
            active = calibration["active"].tolist()
        active = replay(pair, active, tape, start, stop, log)
        if start == 4000:
            checkpoint(folder, stop, bank, active)
            print("Matched saved 4500 weights, private clocks and next pair", flush=True)
        del pair, bank
    train.check_base(codec, frozen)
    print("Verified New, calibration, frozen vision and private AdamW with both switches")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path)
    parser.add_argument("--trace-only", action="store_true")
    args = parser.parse_args()
    if not args.trace_only and args.vision is None:
        parser.error("--vision is required for gradient verification")
    frames, calibration, log = trace(args.out)
    if not args.trace_only:
        import torch
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            gradients(args.out/"Mixed", args.vision, frames, calibration, log)


if __name__ == "__main__":
    main()

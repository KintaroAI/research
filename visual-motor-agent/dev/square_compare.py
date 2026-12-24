"""Task 00426. Paired letter controls, weight movement and open motion tests."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from command_motion import TICKS, acquired
from command_reference import distance, measure
from command_train import checked
from cursor_eval import vector, trials
from folio_eval import archive
from priming_audit import require
from ratecontrol import manifest
import square_world as S
import tencontest_eval as E
import tencontest_open as O
import tencontest_verify as V

LETTERS = "cc39ab0f0b62c2bf73a8b4eede1faa151f4052f2edea57d64727751a9a1338f4"
SWITCH = "572b2fa085ebe0455cd4e0a0e2d16f0347a9ddbe9407ceda6d1d6766c161cf8f"


def paired(old, new):
    """Count paired changes on the same withheld first targets."""
    require(old.shape == new.shape == (180,), "Wrong comparison size")
    a, b = old > 0, new > 0
    return dict(letters_only=int((a & ~b).sum()), squares_only=int((b & ~a).sum()),
                both=int((a & b).sum()), neither=int((~a & ~b).sum()))


def controls(out, letters, switch):
    sources = {letters: manifest(letters, LETTERS), switch: manifest(switch, SWITCH)}
    previous = {p: json.loads(checked(p, files, "summary.json").read_text())
                for p, files in sources.items()}
    study = json.loads((out/"summary.json").read_text())
    require(study["number"] == 411 and previous[letters]["number"] == 410
            and previous[switch]["number"] == 408, "Different studies")
    with (np.load(out/"demos.npz", allow_pickle=False) as now,
          np.load(checked(letters, sources[letters], "demos.npz"), allow_pickle=False) as then):
        for field in ("teach", "return"):
            require(np.array_equal(now[field], then[field]), "Different demonstrations")
    starts = trials()
    comparisons = {}
    for arm, ticks in S.SCHEDULE.items():
        source = switch if arm == "Fresh" else letters
        ref = previous[source]["arms"][arm]["scores"]
        scores = study["arms"][arm]["scores"]
        require(set(scores) == set(ref) == set(map(str, ticks)), "Unpaired checkpoints")
        rows = {}
        for t in ticks:
            name = f"{arm}/forecasts/{t}.npz"
            with (np.load(checked(source, sources[source], name), allow_pickle=False) as a,
                  np.load(out/name, allow_pickle=False) as b):
                for data, row in ((a, ref[str(t)]), (b, scores[str(t)])):
                    require(np.array_equal(data["starts"], starts), "Different test boards")
                    for i, key in enumerate(("hit", "second")):
                        require(np.count_nonzero(data["hit"][:180, i]) == row["held"][key],
                                "Inconsistent recorded click scores")
                counts = paired(a["hit"][:180, 0], b["hit"][:180, 0])
            rows[str(t)] = dict(letters=ref[str(t)]["held"], squares=scores[str(t)]["held"],
                                paired=counts)
        comparisons[arm] = rows
    require(np.array_equal(vector(out/"Ordinary", 100000), vector(out/"Fresh", 100000)),
            "Inconsistent switch predictor")
    taught = vector(out/"Fresh", 100000)
    fresh = {str(t): distance(taught, vector(out/"Fresh", t)) for t in S.SCHEDULE["Fresh"]}
    archive(out/"comparison.json", dict(arms=comparisons, fresh_from_taught=fresh), False)
    measure(out, 410)  # Same full schedules and parameter budgets.
    print("Matched 116 pairs of snapshots, including both hits and identical trial layouts.")


@torch.inference_mode()
def motion(out, letters, vision):
    """Repeat the open vm-00410 probes, requiring byte-identical initial forecasts."""
    torch.use_deterministic_algorithms(True)
    files = manifest(letters, LETTERS)
    baseline = json.loads(checked(letters, files, "motion.json").read_text())
    study = json.loads((out/"summary.json").read_text())
    require(study["number"] == 411, "Expected the square study")
    codec, net = E.initial(vision, "cuda")
    cases = {w: E.base.inputs(codec, w) for w in ("A", "Discs")}
    breakout = E.court_inputs(codec)
    verifier = V.folio_check.initial(vision).cuda()
    inputs = V.encode(verifier)
    truth = E.targets("right")[1]["correct"]
    target, last = O.questions()
    copy = O.score(O.decode(last, target))
    require(copy == baseline["copy"], "Different open control")
    (out/"motion").mkdir(exist_ok=True)
    results = {}
    for arm in S.FULL:
        rows = {}
        for t in TICKS:
            weights = vector(out/arm, t)
            name = f"motion/{arm}_{t}.npz"
            data = E.forecast(codec, net, weights, cases, breakout)
            if t == 0:
                V.compare(checked(letters, files, name), data)
            actual = E.store(out/name, data, truth)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(),
                                                verifier.predictor.parameters())
            V.compare(out/name, V.regenerate(verifier, inputs))
            _, images = O.read(out/name)
            require(actual == O.score(O.decode(images, target)), "Different pixel recount")
            rows[str(t)] = actual
            print(arm, t, "regenerated and recounted", actual["pct"], flush=True)
        before, after = [rows[str(t)]["counts"]["ball"]["hits"] for t in (200000, 300000)]
        copied, n = copy["counts"]["ball"]["hits"], E.TOTALS["ball"]
        learned = acquired(copied, before, after, n)
        kept = study["arms"][arm]["decisions"]["retained"]
        results[arm] = dict(scores=rows, ball_threshold=100*max(copied, before)/n+10,
                            ball_acquired=learned, joint=bool(learned and kept),
                            letters=baseline["arms"][arm]["scores"])
    archive(out/"motion.json", dict(copy=copy, arms=results), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("controls", "motion"))
    for key in ("out", "letters", "switch", "vision"):
        parser.add_argument("--"+key, type=Path, required=key in ("out", "letters"))
    args = parser.parse_args()
    if args.mode == "controls":
        controls(args.out, args.letters, args.switch)
    else:
        motion(args.out, args.letters, args.vision)

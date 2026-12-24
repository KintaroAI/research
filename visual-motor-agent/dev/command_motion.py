"""Task 00425. Did a cursor learner that retained the skill also learn the new ball?"""
import argparse
import json
from pathlib import Path

import torch

from command_schedule import SCHEDULE
from cursor_eval import vector
from folio_eval import archive
from priming_audit import require
import tencontest_eval as E
import tencontest_open as O
import tencontest_verify as V

TICKS = (0, 100000, 200000, 300000, 312000)


def acquired(baseline, before, after, total):
    """At least ten percentage points over both controls, before rounding."""
    require(total > 0 and 0 <= min(baseline, before, after)
            and max(baseline, before, after) <= total, "Invalid ball counts")
    return 10*(after-max(baseline, before)) >= total


@torch.inference_mode()
def run(out, vision):
    torch.use_deterministic_algorithms(True)
    codec, net = E.initial(vision, "cuda")
    cases = {w: E.base.inputs(codec, w) for w in ("A", "Discs")}
    breakout = E.court_inputs(codec)
    verifier = V.folio_check.initial(vision).cuda()
    inputs = V.encode(verifier)
    truth = E.targets("right")[1]["correct"]
    target, last = O.questions()
    copied = E.measure({w: (E.court.visible() if w == "Breakout" else E.base.visible(w))[:, -1]
                        for w in E.ROWS}, truth)
    require(copied == O.score(O.decode(last, target)), "Open control mismatch")
    study = json.loads((out/"summary.json").read_text())
    require(study["number"] == 410, "Expected task 00425")
    folder = out/"motion"
    folder.mkdir(exist_ok=True)
    initial = None
    results = {}
    for arm in SCHEDULE[410]:
        rows = {}
        for t in TICKS:
            weights = vector(out/arm, t)
            path = folder/f"{arm}_{t}.npz"
            data = E.forecast(codec, net, weights, cases, breakout)
            actual = E.store(path, data, truth)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(),
                                                verifier.predictor.parameters())
            V.compare(path, V.regenerate(verifier, inputs))
            losses, images = O.read(path)
            require(actual == O.score(O.decode(images, target)), "Different pixel recount")
            if t == 0:
                raw = {w: (images[w].tobytes(), losses[w].tobytes()) for w in O.SIZES}
                if initial is None:
                    initial = raw
                require(initial == raw, "Different starting forecasts")
            rows[str(t)] = actual
            print(arm, t, "regenerated and recounted", actual["pct"], flush=True)
        before, after = [rows[str(t)]["counts"]["ball"]["hits"] for t in (200000, 300000)]
        copy = copied["counts"]["ball"]["hits"]
        n = E.TOTALS["ball"]
        learned = acquired(copy, before, after, n)
        kept = study["arms"][arm]["decisions"]["retained"]
        results[arm] = dict(scores=rows, ball_threshold=100*max(copy, before)/n+10,
                            ball_acquired=learned, joint=bool(learned and kept))
    archive(out/"motion.json", dict(copy=copied, arms=results), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(**vars(parser.parse_args()))

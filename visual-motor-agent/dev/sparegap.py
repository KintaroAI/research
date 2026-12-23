"""Task 00401. Admit a previously unused challenger on a smaller error advantage."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

import alarmgap
from alarmgap import PLAN, SAVES, VISITS, load_weights, primary
from folio_eval import archive
from priming_audit import require

ARMS = ("Fresh", "Half")
MARGINS = {arm:{"unused": .1, "used": m} for arm, m in zip(ARMS, (.25, .5))}
MEDIA_RULE = "Switch for >10% lower error if unused. Otherwise require >25% or >50%. Both use the alarm."


class Alarm(alarmgap.Alarm):
    def __init__(self, arm):
        super().__init__("Quarter")
        self.hurdles = MARGINS[arm]

    def observe(self, costs):
        best = costs.sum(1).argmin()
        self.margin = self.hurdles["used" if self.count[best] else "unused"]
        return super().observe(costs)


def fit(out, arm, vision, discs, tape):
    # The original driver constructs its own router. Scope the replacement
    # to one training process and restore it even on a failed integrity check.
    previous, margins = alarmgap.Alarm, alarmgap.MARGINS
    try:
        alarmgap.Alarm = Alarm
        alarmgap.MARGINS = {**margins, **MARGINS}
        alarmgap.fit_alarm(out, arm, vision, discs, tape)
    finally:
        alarmgap.Alarm, alarmgap.MARGINS = previous, margins


def compare(out, control):
    with np.load(control/"Ten"/"training.npz") as ref:
        for arm in ARMS:
            with np.load(out/arm/"training.npz") as f:
                for key in ("chosen", "losses", "scores", "sha256"):
                    np.testing.assert_array_equal(f[key][:97], ref[key][:97], strict=True)
                np.testing.assert_array_equal(f["row_sha256"][:98], ref["row_sha256"][:98], strict=True)
    archive(out/"control.json", dict(episodes=97, ticks=48500, arm="Ten"), False)


def reconstruct(arm, costs):
    """Independent scalar audit using per-writer histories instead of router state."""
    require(costs.dtype == np.float32 and costs.ndim == 3 and costs.shape[1:] == (5, 2)
            and (costs >= 0).all(), "Invalid alarm evidence")
    require(arm in ("Fresh", "Half"), "Unknown margin")
    ordinary = .75 if arm == "Fresh" else .5
    totals = costs[:, :, 0]+costs[:, :, 1]
    require(np.isfinite(totals).all(), "Bad combined error")
    history = [[] for _ in range(5)]
    writers, events = [], []
    for i, errors in enumerate(totals.tolist()):
        proposed = min(range(5), key=errors.__getitem__)
        threshold = ordinary if history[proposed] else .9
        if writers and errors[proposed] >= threshold*errors[writers[-1]]:
            proposed = writers[-1]
        winner = proposed
        counts = list(map(len, history))
        means = [sum(h)/len(h) if h else None for h in history]
        if counts[proposed] >= 32 and errors[proposed] > 3*means[proposed]:
            alternatives = [(v, k) for k, v in enumerate(errors) if k != proposed
                            and counts[k] >= 32 and v <= 3*means[k]]
            if alternatives:
                winner, reason = min(alternatives)[1], "trained"
            elif 0 in counts:
                winner, reason = counts.index(0), "untouched"
            else:
                reason = "keep"
            events.append(dict(episode=i+1, start=i*500+1, decision=i*500+24,
                               previous=writers[-1], proposal=proposed, writer=winner,
                               errors=errors, counts=counts, means=means, reason=reason))
        history[winner].append(errors[winner])
        writers.append(winner)
    return np.array(writers, dtype=np.uint8), events


def decisions(arm, costs):
    return reconstruct(arm, costs)[0]


def verify(out, summary):
    tests, alarms = {}, {}
    for arm in ARMS:
        with np.load(out/arm/"training.npz") as trace:
            tests[arm] = primary(trace["chosen"], summary["arms"][arm])
            _, alarms[arm] = reconstruct(arm, trace["scores"])
    archive(out/"alarm.json", dict(events=alarms, primary=tests, writer_index_base=0,
                                   episode_index_base=1), False)
    print("Alarm counts", {k:len(v) for k, v in alarms.items()}, "tests", tests, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "eval", "check", "media"))
    for key in ("out", "vision", "discs", "tape"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.stage == "train":
        if args.arm is None:
            parser.error("Training requires --arm")
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            fit(args.out, args.arm, args.vision, args.discs, args.tape)
    elif args.stage == "eval":
        import five_eval
        five_eval.evaluate(args.out, args.vision, args.workers, ARMS, SAVES, load_weights)
    elif args.stage == "check":
        import five_check
        original = five_check.VISITS
        visits = (*original[:2], ("Discs", 960, 480), *original[3:])
        extra = (96000, 144000, 168000, 240000, 264000)
        readings = sorted(set(five_check.schedule(visits)[1]).union(extra))
        result = five_check.audit(args.out, args.vision, args.discs, args.tape, args.workers,
                                  args.replay, arms=ARMS, choose=decisions, margins=MARGINS,
                                  visits=visits, ticks=readings, late=48000)
        verify(args.out, result)
    else:
        import five_media
        five_media.render(args.out, args.vision, args.discs, args.tape, spec=sys.modules[__name__],
                          number=386)


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:
        compare(*map(Path, sys.argv[2:]))
    else:
        main()

"""Task 00389. Changing the switch margin after protecting the original A specialist."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

import five_train as base
from correction_model import check_base
from five_train import A, N, load_weights, prepare, row_digest, snapshot
from fivegap import PLAN, SAVES, VISITS
from folio_eval import archive
from priming_audit import require

ARMS = ("Quarter", "Ten")
MARGINS = {"Quarter": .25, "Ten": .1}
MEDIA_RULE = "A challenger needs >25% or >10% lower error. The same alarm can override either policy."


class Alarm:
    """Opening errors of assigned episodes only. Idle forecasts never enter the mean."""
    def __init__(self, arm):
        self.margin = MARGINS[arm]
        self.count = np.zeros(N, np.int64)
        self.total = np.zeros(N, np.float64)
        self.previous = None

    def observe(self, costs):
        winner = base.choose(costs, self.previous, self.margin)
        errors = costs.sum(1).astype(np.float64)
        mean = self.total / np.maximum(self.count, 1)
        normal = errors <= 3*mean
        trained = self.count >= 32
        if trained[winner] and not normal[winner]:
            eligible = np.flatnonzero(trained & normal)
            unused = np.flatnonzero(self.count == 0)
            if len(eligible):
                winner = int(eligible[errors[eligible].argmin()])
            elif len(unused):
                winner = int(unused[0])
        self.count[winner] += 1
        self.total[winner] += errors[winner]
        self.previous = winner
        return winner


def reconstruct(arm, costs):
    """Independent scalar audit using per-writer histories instead of router state."""
    require(costs.dtype == np.float32 and costs.ndim == 3 and costs.shape[1:] == (5, 2)
            and (costs >= 0).all(), "Invalid alarm evidence")
    require(arm in ("Quarter", "Ten"), "Unknown margin")
    threshold = .75 if arm == "Quarter" else .9
    totals = costs[:, :, 0]+costs[:, :, 1]
    require(np.isfinite(totals).all(), "Bad combined error")
    history = [[] for _ in range(5)]
    writers, events = [], []
    for i, errors in enumerate(totals.tolist()):
        proposed = min(range(5), key=errors.__getitem__)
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


def primary(writers, report):
    """Require the same retained D predictor across all readings after acquisition."""
    from five_check import NAMES
    first = int(writers[0])
    points = sorted(map(int, report["rows"]))
    def score(t, j, world):
        return report["rows"][str(t)][NAMES[j]]["pct"][world]
    failed = [t for t in points if 24000 <= t <= 288000 and score(t, first, "A") < 80]
    learned = []
    for j in range(5):
        if j == first:
            continue
        for t in points:
            if 24000 < t <= 48000 and j in writers[48:t//500] and score(t, j, "D") >= 80:
                dips = [u for u in points if t < u <= 300000 and score(u, j, "D") < 80]
                learned.append(dict(writer=j, reached=t, failures=dips))
                break
    passed = (not failed and any(not d["failures"] for d in learned)
              and not report["old_failures"] and not report["late_failures"])
    return dict(first=first, a_failures=failed, trained_d=learned, passed=passed)


def verify(out, summary):
    tests, alarms = {}, {}
    for arm in ARMS:
        with np.load(out/arm/"training.npz") as trace:
            tests[arm] = primary(trace["chosen"], summary["arms"][arm])
            _, alarms[arm] = reconstruct(arm, trace["scores"])
    archive(out/"alarm.json", dict(events=alarms, primary=tests, writer_index_base=0,
                                   episode_index_base=1), False)
    print("Alarm counts", {k:len(v) for k, v in alarms.items()}, "tests", tests, flush=True)


def fit_alarm(out, arm, vision, discs, tape):
    """Use only completed observations. The data source alone knows the visits."""
    visits, margin = VISITS, MARGINS[arm]
    plan, saves = PLAN, SAVES
    A.check_schedule(plan)
    frames = A.read_tape(tape, True)
    require(hashlib.sha256(frames).hexdigest() == A.TAPE_DIGEST, "Unexpected Discs recording")
    codec, trainers, source = A.initialize(vision, discs, N)
    visual = {k:v.cpu() for k,v in codec.state_dict().items()}
    router = Alarm(arm)
    folder = prepare(out, arm, codec, source, visits, saves, margin)
    chosen = np.empty(len(plan), np.uint8)
    scores = np.empty((len(plan), N, 2), np.float32)
    hashes = np.empty((len(plan), 32), np.uint8)
    losses = trainers[0].bank.rows.new_empty((len(plan), 469, 2))
    rows = np.empty((len(plan)+1, N, 32), np.uint8)
    rows[0] = np.stack([row_digest(t) for t in trainers])
    ends = set(500*np.cumsum([v[2] for v in visits]))
    snapshot(folder, 0, trainers, True)
    start = time.monotonic()
    for i, task in enumerate(plan):
        x = A.data.frames(*task, frames)
        hashes[i] = np.frombuffer(hashlib.sha256(x).digest(), np.uint8)
        batch = torch.from_numpy(x).cuda()
        scores[i] = A.evidence(codec, trainers, batch[:24].clone())
        winner = router.observe(scores[i])
        chosen[i] = winner
        frozen = [(t.bank, t.bank.rows.clone()) for j,t in enumerate(trainers) if j != winner]
        for j in range(469):
            losses[i,j].copy_(trainers[winner].step(batch[None,j:j+32])[2:4])
        for bank, before in frozen:
            require(torch.equal(bank.rows, before), "Idle model or moments changed")
        rows[i+1] = rows[i]
        rows[i+1,winner] = row_digest(trainers[winner])
        for j,t in enumerate(trainers):
            count = int((chosen[:i+1] == j).sum())*469
            require(t.count == count and t.bank.steps.item() == A.PRIOR+count, "Wrong clock")
        tick = (i+1)*500
        if tick in saves:
            check_base(codec, visual)
            require(torch.isfinite(losses[:i+1]).all().item(), "Nonfinite loss")
            snapshot(folder, tick, trainers, tick in ends)
            print(arm, tick, np.bincount(chosen[:i+1], minlength=N).tolist(),
                  "writer", winner+1, round(time.monotonic()-start, 2), "seconds", flush=True)
    np.savez(folder/"training.npz", sha256=hashes, chosen=chosen, scores=scores,
             losses=losses.cpu().numpy(), row_sha256=rows)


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
            fit_alarm(args.out, args.arm, args.vision, args.discs, args.tape)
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
                          number=374)


if __name__ == "__main__":
    main()

"""Task 00386. Vary only the five starting points along the A and Discs trajectory."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

import five_train as base
from correction_model import check_base
from five_train import A, ARMS, N, PLAN, SAVES, VISITS, load_weights, row_digest, snapshot
from folio_eval import archive
from priming_audit import require

# Order maps the original starting point to T1. Pin each input independently.
DIGESTS = {
    960000: "c1634f3bd196a34d5717ea611358c17bd5c6ae3bb44dc6aaa501aafb2a560581",
    959500: "58318d2045304fc6e201da9d6a832c46980952a66a2a3f1de59f3f85e31e436b",
    720000: "9b94e99dd744b3fbab598e5eed1bd552f6118abbcceffecec2f17edb958b8753",
    963000: "8080c66d69ec17d38e2423805d234bf2dc398fc214296b63495e09b7bbc116b2",
    972000: "e0bac0fc197b34fd6ca1651a0172bc9f863097c7a85f64c5b385cb41c451ea48",
}
CLOCKS = [tick//500*469 for tick in DIGESTS]


def check_schedule(plan):
    # A-only continuation in the two latest parents adds 24 boards after the
    # alternating portion already covered by assignment_train.check_schedule.
    additional = [("A", i) for i in range(1920, max(DIGESTS)//500)]
    A.check_schedule([*additional, *plan])


def read_parent(discs, tick):
    path = discs/"Run"/f"{tick}.pt"
    token = hashlib.sha256(path.read_bytes()).hexdigest()
    require(token == DIGESTS[tick], "Incorrect starting model")
    state = A.T.checkpoint(path.parent, tick, "Pixels")
    require(state["updates"] == tick//500*469, "Incorrect starting clock")
    return state, dict(experiment=241, tick=tick, sha256=token)


def initialize(vision, discs):
    codec, net, first = A.T.setup("Pixels", vision, None)
    trainers = [first] + [A.T.M.Trainer(codec, net, None) for _ in range(N-1)]
    parents = []
    for learner, tick in zip(trainers, DIGESTS, strict=True):
        state, source = read_parent(discs, tick)
        parents.append(source)
        bank = learner.bank
        require(bank.direct and bank.opt.param_groups[0]["lr"] == 3.e-5, "Wrong optimizer")
        bank.rows[0, 0].copy_(state["weights"])
        bank.rows[0, 1:].copy_(state["moments"])
        bank.steps.fill_(state["updates"])
    require(len({t.bank.rows.data_ptr() for t in trainers}) == N, "Shared model storage")
    return codec, trainers, parents


def prepare(out, arm, codec, sources, margin):
    folder = out/arm
    folder.mkdir(parents=True, exist_ok=False)
    for part in ("weights", "moments"):
        (folder/part).mkdir()
    info = dict(arm=arm, source=sources, seed=1, visits=VISITS, saves=SAVES, n=N, margin=margin,
                base_sha256=A.shared_vision.SHA256, frames_sha256=A.TAPE_DIGEST,
                prior_updates=CLOCKS, model=codec.cfg, lr=A.T.M.LR, torch=str(torch.__version__),
                cuda=torch.version.cuda, device=torch.cuda.get_device_name())
    archive(folder/"info.json", info, False)
    return folder


def fit(out, arm, vision, discs, tape):
    check_schedule(PLAN)
    frames = A.read_tape(tape, True)
    require(hashlib.sha256(frames).hexdigest() == A.TAPE_DIGEST, "Unexpected Discs recording")
    codec, trainers, sources = initialize(vision, discs)
    visual = {k:v.cpu() for k, v in codec.state_dict().items()}
    margin = base.MARGINS[arm]
    folder = prepare(out, arm, codec, sources, margin)
    plan, saves, visits = PLAN, SAVES, VISITS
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
        winner = base.choose(scores[i], int(chosen[i-1]) if i else None, margin)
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
            require(t.count == count and t.bank.steps.item() == CLOCKS[j]+count, "Wrong clock")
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
            fit(args.out, args.arm, args.vision, args.discs, args.tape)
    elif args.stage == "eval":
        import five_eval
        five_eval.evaluate(args.out, args.vision, args.workers, ARMS, SAVES, load_weights)
    elif args.stage == "check":
        import distinctfive_check
        distinctfive_check.audit(args.out, args.vision, args.discs, args.tape, args.workers, args.replay)
    else:
        import five_media
        five_media.render(args.out, args.vision, args.discs, args.tape, spec=sys.modules[__name__],
                          number=371)


if __name__ == "__main__":
    main()

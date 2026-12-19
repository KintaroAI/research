"""Train the task 00210 schedules with the same Eight update as task 00207."""
import argparse
from pathlib import Path

import torch

import cadence as C
import returns_plan as P


def train(out, arm, seed):
    ends = P.cycles(arm)
    block = P.BLOCKS[arm]
    if any(end % (2 * block) for end in ends):
        raise ValueError("Each saved cycle must include equal visits")
    C.life(out, arm, seed, limit=ends[-1], block=block, ends=ends, halves=P.halves(arm),
           feedback=P.FEEDBACK if arm == "Feedback" else None, tape_length=P.LENGTH)


def parity():
    """Check captured updates and the two time scales against independent dense math."""
    torch.manual_seed(24)
    captured, direct = [C.L.Model(C.MODEL).cuda() for _ in range(2)]
    direct.load_state_dict(captured.state_dict())
    tr = C.Trainer(captured, "Feedback", halves=(3000,), feedback=(3000, 7000))
    ref = C.Trainer(direct, "Return", halves=(3000,))
    ref.graph = False
    slow = ref.average.live.double()
    for i in range(105):
        batch = torch.randint(256, tr.batch.shape, device="cuda", dtype=torch.uint8)
        got, expected = tr.step(batch).clone(), ref.step(batch)
        provisional = ref.average.live.double()
        slow = slow + (provisional - slow) * (1 - 2 ** (-1 / 3000))
        projected = slow + (provisional - slow) * 2 ** (-1 / 7000)
        torch.testing.assert_close(tr.average.values["H3000"], slow, rtol=0, atol=1e-12)
        torch.testing.assert_close(tr.average.live, projected.float(), rtol=1.2e-7, atol=1e-12)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        if i in (4, 5, 6, 104):
            print(i + 1, "largest feedback change", (tr.average.live - provisional).abs().max().item())
            assert not torch.equal(tr.average.live, provisional.float())
        # Use identical rounded FP32 values on the next gradient to isolate each step.
        ref.average.live.copy_(tr.average.live)
    print("Graph replay and direct updates agree through 105 steps of active feedback.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arm", choices=P.BLOCKS)
    parser.add_argument("--seed", type=int, choices=(1, 2))
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            parity()
        elif args.out and args.arm and args.seed:
            train(args.out, args.arm, args.seed)
        else:
            parser.error("Supply --out, --arm and --seed for training")


if __name__ == "__main__":
    main()

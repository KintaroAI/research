"""Task 00222. Test dynamic expert loads, gradients, captures and changing assignments."""
import copy

import torch

import composite_train as T
from composite_experts import layout, reference
from composite_gemm import Grouped


def gemm():
    torch.manual_seed(222)
    for sizes in ([0, 0, 2048] + [0]*17, [1, 31, 32, 33, 37, 71, 93, 433, 0, 7]*2,
                  [64]*20, [0]*19+[1]):
        counts = torch.tensor(sizes, device="cuda")
        prefix, blocks = layout(counts)
        x = torch.randn((sum(sizes), 192), device="cuda", requires_grad=True)
        w = torch.randn((20, 192, 192), device="cuda", requires_grad=True)
        y = Grouped.apply(x, w, prefix, blocks)
        want = reference(x, w, prefix.cpu())
        dy = torch.randn_like(y)
        pairs = zip((y, *torch.autograd.grad(y, (x, w), dy)),
                    (want, *torch.autograd.grad(want, (x, w), dy)))
        for actual, expected in pairs:
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=.0003)
    print("Grouped forward and both derivatives agree, including empty experts")


def parity(arm, factory=T.build):
    a = factory(arm, 1).cuda()
    b = copy.deepcopy(a)
    if arm != "Dense":
        fast, slow = (m.predictor.blocks[2].mlp for m in (a, b))
        slow.slow = True
        x = torch.randn((8, 128, 192), device="cuda", requires_grad=True)
        frames = torch.randint(256, (8, 24, 64, 64), device="cuda", dtype=torch.uint8)
        fast.prepare(frames)
        slow.prepare(frames)
        y, ref = fast(x), slow(x)
        torch.testing.assert_close(y, ref, atol=1.e-5, rtol=1.e-4)
        dy = torch.randn_like(y)
        for p, q in zip(torch.autograd.grad(y, (x, *fast.parameters()), dy),
                        torch.autograd.grad(ref, (x, *slow.parameters()), dy)):
            torch.testing.assert_close(p, q, atol=2.e-4, rtol=1.e-4)
        slow.slow = False
    captured = T.Trainer(a, arm != "Dense")
    eager = T.Trainer(b, arm != "Dense")
    eager.graph = False  # Same fused optimizer, same batches, no graph replay.
    for i in range(11):
        batch = torch.randint(256, (8, 32, 64, 64), device="cuda", dtype=torch.uint8)
        if i % 2:
            batch.fill_(20)
        loss = captured.step(batch)
        ref = eager.step(batch)
        torch.testing.assert_close(loss, ref, rtol=0, atol=0)
    for p, q in zip(a.parameters(), b.parameters()):
        torch.testing.assert_close(p, q, rtol=0, atol=0)
    print(arm, "graph replay matches 11 eager updates exactly")


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        gemm()
        for arm in T.ARMS:
            parity(arm)

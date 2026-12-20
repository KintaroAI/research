"""Task 00218. Compare resumed and uninterrupted grouped updates across a toy switch."""
from io import BytesIO

import numpy as np
import torch

import joint_long as J
import learning_mask as M


def parity():
    torch.manual_seed(218)
    mask = M.F.partition(M.F.TOTAL)

    def fresh():
        return M.Trainer(M.C.L.Model(M.C.MODEL).cuda(), mask)

    # Switch at the synthetic boundary. The subsequent rows include mixed windows
    # and replay from the previous period. Both paths have state before reload.
    boundary, total = 64, 112
    tape = torch.randint(128, (total, 64, 64), dtype=torch.uint8, device="cuda")
    tape[boundary:] += 128
    draws = M.schedule(1, total)
    np.testing.assert_array_equal(draws[:boundary-31], M.schedule(1, boundary))
    windows = tape.unfold(0, 32, 1).movedim(-1, 1)
    probe = tape[None, :24]
    n = 0
    for rule in ("C", "Known"):
        a = fresh()
        for i, origins in enumerate(draws):
            tick = i + 32
            if tick == boundary+1:
                expected = dict(step=J.RESUME, updates=a.count, halves=[a.signature(k) for k in (0, 1)],
                                forecasts=a.probe(probe))
                buf = BytesIO()
                torch.save(a.training(M.F.MASK_HASH), buf)
                buf.seek(0)
                b = fresh()
                J.load_state(b, buf, probe, expected)
            batch = windows.index_select(0, torch.as_tensor(origins, device="cuda"))
            predicted, errors = a.assign(batch)
            if tick <= boundary:
                routes = np.full(8, 2, np.int8)
            elif rule == "Known":
                routes = ((origins + 31) >= boundary).astype(np.int8)
            else:
                routes = predicted.cpu().numpy()
            if tick > boundary:
                routing, observed = b.assign(batch)
                if not torch.equal(predicted, routing) or not torch.equal(errors, observed):
                    raise ValueError("Selection mismatch after restart")
                b.learn(batch, routes)
                n += 1
            a.learn(batch, routes)
            if tick > boundary:
                for k in (0, 1):
                    if a.signature(k) != b.signature(k):
                        raise ValueError("Optimizer or parameter mismatch")
        if a.probe(probe) != b.probe(probe):
            raise ValueError("Forecast mismatch")
    print(f"All {n} resumed batches matched uninterrupted training through the switch.")


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        parity()

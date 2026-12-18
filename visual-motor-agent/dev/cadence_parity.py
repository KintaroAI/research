"""Verify CUDA graph capture against direct fused steps on changing inputs."""
import torch
from torch.nn.utils import parameters_to_vector

import cadence as C


def check():
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(24)
    graph_model, direct_model = [C.L.Model(C.MODEL).cuda() for _ in range(2)]
    direct_model.load_state_dict(graph_model.state_dict())
    tr = C.Trainer(graph_model, "Balance")
    direct = C.Trainer(direct_model, "Balance")
    direct.graph = False
    for i in range(105):
        batch = torch.randint(0, 256, tr.batch.shape, device="cuda", dtype=torch.uint8)
        lhs = tr.step(batch).clone()
        rhs = direct.step(batch)
        if i in (4, 5, 6, 9, 99, 104):
            print(i+1, (lhs-rhs).abs().max().item(),
                  (tr.average.live-direct.average.live).abs().max().item())
            torch.testing.assert_close(lhs, rhs)
            torch.testing.assert_close(tr.average.live, direct.average.live)
            torch.testing.assert_close(tr.balance.power, direct.balance.power)
            torch.testing.assert_close(tr.average.values, direct.average.values)
    for opt in tr.opts:
        assert all(opt.state[p]["step"].item() == 105 for p in opt.param_groups[0]["params"])
    torch.testing.assert_close(parameters_to_vector(graph_model.parameters()), tr.average.live)
    print("Graph matches direct training through the first homeostatic adjustment.")


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        check()

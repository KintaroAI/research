"""Task 00464. Compare cached and direct 24-frame inference on recorded decisions."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

import eight
from eight_eval import load
from mazetemp import N, TEMPS, choose, parent_file
from mazetemp_eval import Reader, batched, intensities
from mazetemp_verify import hand
from priming_audit import require


def sample(out):
    data = load(out/"inputs.npz")
    scenes = []
    for arm, temperature in TEMPS.items():
        rows = load(out/f"run/{arm}.npz")
        for ids in np.array_split(np.arange(N), 6):
            for t in (0, 7, 16, 31):
                i = ids[rows["actions"][ids, t] >= 0][0]
                scenes.append((hand(data, rows, i, t), rows["totals"][i, t], temperature,
                               data["uniform"][i, t], rows["actions"][i, t]))
    return tuple(np.stack(column) for column in zip(*scenes, strict=True))


@torch.inference_mode()
def check(out, parent, vision):
    torch.use_deterministic_algorithms(True)
    history, totals, temperatures, draws, actions = sample(out)
    codec, net = eight.initial(vision, "cuda")
    weights = np.load(parent_file(parent, "demo/weights/1000000.npy"), allow_pickle=False)
    vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
    x = torch.from_numpy(history).cuda()
    full = batched(lambda f: eight.forecast(codec, net, f)[:, 0], x)
    reader = Reader(codec, net, x)
    cached = batched(reader.first, reader.codes[:, ::4].contiguous())
    sums = intensities(cached).cpu().numpy()
    np.testing.assert_array_equal(sums, totals)
    # Decode both future groups without caching, using the exact recorded encoder codes.
    z = reader.codes[:, ::4].contiguous()
    def decode(z):
        pred = z[:, -1:]+net.ahead_block(z)
        return (255*codec.paint(pred)[:, 0]).round().clamp(0, 255).byte()
    reference = batched(decode, z)
    require(torch.equal(cached, reference), "Decoding only the first group affected results")
    delta = abs(full.short()-cached.short()).max().item()
    require(delta <= 1, "Forward paths differ by more than one gray level")
    actual = intensities(full).cpu().numpy()
    np.testing.assert_array_equal(actual.argmax(1), totals.argmax(1))
    np.testing.assert_array_equal(choose(actual, temperatures, draws), actions)
    print("Matched cached totals and both greedy and sampled choices on", len(actions),
          "records. Direct GPU inference max pixel difference", delta,
          "max total difference", abs(actual-sums).max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "parent", "vision"):
        parser.add_argument("--"+field, type=Path, required=True)
    check(**vars(parser.parse_args()))

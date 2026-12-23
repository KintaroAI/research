"""Task 00407. Byte forecasts at +1…+8, and separate reconstructions with the answer."""
import hashlib
import json

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

import cliptime as C
import shift_check as S
from folio_check import require
from folio_eval import archive

MANIFEST = "6a30d8a509764461c58a7b46152ebaf5625e367fd1944a00c48b3bce3cf78ec7"


def old_forecast(bank):
    manifest = (bank/"SHA256RESULT").read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == MANIFEST, "Wrong parent")
    sha = {line.split("  ")[1]: line.split("  ")[0] for line in manifest.decode().splitlines()}
    state = "Cold/state_1000000.json"
    old = f"Cold/forecasts/{C.T4}.npz"
    for k in (state, old):
        require(hashlib.sha256((bank/k).read_bytes()).hexdigest() == sha[k], "Changed source")
    require(json.loads((bank/state).read_text())["weights"][3] == C.T4, "Expected T4")
    with np.load(bank/old, allow_pickle=False) as raw:
        return raw["A_pixels"]


def open_movies():
    h, y, *_ = S.exam("right")
    original = C.cross_data.exam("A")
    results = []
    for movie, name in ((h, "history"), (y, "future")):
        require(np.array_equal(movie, original[name]), "Open board mismatch")
        a = S.pixels(movie)
        require(np.array_equal(a, C.cross_data.render(movie)), "Open image mismatch")
        results.append(a.reshape(896, -1, 64, 64))
    return results


def byte(value):
    require(torch.isfinite(value).all().item(), "Invalid forecast")
    return (value*255.).round().clamp(0, 255).byte().cpu().numpy()


@torch.inference_mode()
def evaluate(out, bank, vision):
    torch.use_deterministic_algorithms(True)
    parent = old_forecast(bank)
    h, y = open_movies()
    histories = torch.from_numpy(h).cuda().split(64)
    targets = torch.from_numpy(y).cuda().split(64)
    for group in C.GROUPS:
        base = out/f"g{group}"
        codec, net = C.start(vision, bank, group)
        past = [codec.codes(x) for x in histories]
        control = []
        for truth in targets:
            packed = C.expand(truth, group)
            require(torch.equal(packed[:, ::4//group], truth), "Changed target sequence")
            decoded = codec.paint(codec.codes(packed))
            control.append(byte(C.collect(decoded, group)))
        archive(base/"reconstruction.npy", np.concatenate(control), False)
        for t in C.TICKS:
            a = np.load(base/f"weights_{t}.npy", allow_pickle=False)
            require(a.dtype == np.float32 and a.shape == (2699200+(8//group-2)*192,)
                    and np.isfinite(a).all(), "Invalid stored predictor")
            w = torch.from_numpy(a).cuda()
            if t == 0:
                require(torch.equal(w, torch.nn.utils.parameters_to_vector(net.parameters())),
                        "Changed initialization")
            vector_to_parameters(w, net.parameters())
            images = []
            for z in past:
                output = z[:, -1:]+net.ahead_block(z)
                images.append(byte(C.collect(codec.paint(output), group)))
            images = np.concatenate(images)
            if t == 0 and group == 4:
                np.testing.assert_array_equal(images[:, 6], parent, strict=True)
                print("Matched all 896 original +7 forecasts", flush=True)
            archive(base/f"forecast_{t}.npy", images, False)
            print(group, t, hashlib.sha256(images).hexdigest(), flush=True)


if __name__ == "__main__":
    evaluate(**vars(C.arguments()))

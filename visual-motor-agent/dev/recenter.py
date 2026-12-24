"""Task 00428. Read L6 on unlabeled boards outside both vm-00412 splits."""
import argparse
from pathlib import Path

import numpy as np
import torch

from command_train import checked
from correction_model import check_base
from cursor_eval import initial, vector
from cursor_train import digest
from folio_eval import archive
from movecheck import capture, FULL, SOURCE
from priming_audit import require
from ratecontrol import manifest
import shared_vision
import square_world
from stream_live import save

PROBE = "7fd930ba52a12421e92f2414ddb93a120ba5342222a92f28bd463a4371bc8b62"
TAUGHT = 100000
TICKS = (TAUGHT, 100032, 100500, 110000, 300000)


def complement(excluded):
    """Use only board identities. No command selection or curriculum."""
    require(excluded.shape == (408, 2) and excluded.dtype == np.int16
            and np.all((0 <= excluded) & (excluded < 36))
            and np.all(excluded[:, 0] != excluded[:, 1])
            and len(np.unique(excluded, axis=0)) == 408, "Bad vm-00412 layout list")
    keep = ~np.eye(36, dtype=bool)
    keep[tuple(excluded.T)] = False
    pairs = np.argwhere(keep).astype(np.int16)
    require(pairs.shape == (852, 2), "Unexpected calibration size")
    return pairs


@torch.inference_mode()
def run(out, parent, probe, vision):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use vm-00412 evaluation card")
    refs = manifest(probe, PROBE)
    files = manifest(parent, SOURCE)
    with np.load(checked(probe, refs, "boards.npz"), allow_pickle=False) as f:
        pairs = complement(f["pairs"])
    (out/"features").mkdir(parents=True, exist_ok=True)
    save(out/"calibration.npz", dict(pairs=pairs))
    images = square_world.boards()[tuple(pairs.T)]
    histories = torch.from_numpy(images[:, None].repeat(24, axis=1)).cuda()

    codec, net = initial(vision, "cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    require(not net.training and not any(p.requires_grad for p in net.parameters()),
            "Trainable predictor")
    checks = {}
    for arm in FULL:
        for tick in TICKS:
            for name in (f"weights/{tick}.npy", f"state_{tick}.json"):
                checked(parent, files, f"{arm}/{name}")
            weights = vector(parent/arm, tick)
            before = digest(weights)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
            # Preserve the original forecast path and batch size. Only this tap enters calibration.
            layer = capture(codec, net, histories)["L6"]
            check_base(codec, frozen)
            after = torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy()
            require(digest(after) == before and all(p.grad is None for p in net.parameters()),
                    "Predictor changed")
            key = f"{arm}_{tick}"
            checks[key] = before
            save(out/"features"/f"{key}.npz", dict(L6=layer))
            print(key, len(layer), "unlabeled boards, frozen", flush=True)
    archive(out/"capture.json", dict(source=SOURCE, probe=PROBE, vision=shared_vision.SHA256,
                                     device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                                     cuda=torch.version.cuda, predictors=checks), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "probe", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))

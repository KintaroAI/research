"""F621 frozen builders. H reads A's top and C's lower levels independently."""
import os
from pathlib import Path

import torch

from .audit import load, require
from .geometry import PIN
from .model import digest
from .routing import Merger
from .verify_route import means

ARMS = ("A","C","H","L","M")
TRAIN = ("L","M")


def reference():
    run = Path(os.environ["ROUTE_MODELS"])
    require(digest(run/"training.json")==PIN["training.json"], "F619 revision")
    return load(run/"training.json")


def frozen(folder, name, meta):
    checkpoint = folder/(name+".pt")
    require(digest(checkpoint)==meta["arms"][name]["sha256"], ("weights changed",name))
    model = Merger("C")
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    return model.requires_grad_(False).eval()


def builders(original_only=False):
    base = reference()
    net = frozen(Path(os.environ["ROUTE_MODELS"]),"C",base)

    @torch.inference_mode()
    def hybrid(ordered):
        # Never combine the learned children to construct the top means.
        top = means(ordered)[2]
        lower = net.stack(torch.from_numpy(ordered),2)
        return [lower[0].numpy(),lower[1].numpy(),top]

    result = dict(A=means, C=net.encode, H=hybrid)
    if not original_only:
        folder = Path(os.environ["REPAIR_MODELS"])
        meta = load(folder/"training.json")
        require(all(meta[k]==base[k] for k in ("manifest","stream_sha256","seed","steps")),
                "mismatched stream")
        for name in TRAIN:
            result[name] = frozen(folder,name,meta).encode
    return result

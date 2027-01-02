"""F622. Change only the last pair scores. The upstream learned pairs stay private."""
import os
from pathlib import Path

import numpy as np
import torch

from .audit import require
from .repair import builders as original, frozen, reference
from .verify_route import means

ARMS = ("A", "H", "P")
REFS = ("A", "H")


def prior():
    return Path(os.environ["MIDDLE_PRIOR"])


def builders():
    old = original(original_only=True)
    net = frozen(Path(os.environ["ROUTE_MODELS"]), "C", reference())

    @torch.inference_mode()
    def middle(ordered):
        pair, _, top = means(ordered)
        # Feeding mean pairs into the network here would also change the quartet decision.
        _, learned = net.stack(torch.from_numpy(ordered), 2)
        return [pair, learned.numpy(), top]

    return dict(A=old["A"], H=old["H"], P=middle)


def check_layers(stacks):
    a, h, p = (stacks[name] for name in ARMS)
    require(np.array_equal(a[2],h[2]), "different H top")
    for j, baseline in enumerate((a[0],h[1],h[2])):
        require(p[j].dtype==baseline.dtype and np.array_equal(p[j],baseline),
                ("changed P vector", j))

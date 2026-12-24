"""Task 00417. Repeat vm-00401 from its original starts for one million ticks."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from folio_eval import archive
from longthird_inputs import PREFIX, PREFIX_TICKS
from priming_audit import require
import tencontest as T
import thirdworld as prior
from thirdworld import NAMES, ORDER, SEED

SAVES = (*prior.SAVES, *range(120000, 480000, 60000), 476000, 478000,
         *range(480000, 960001, 60000), *range(978000, 1000001, 2000))
FULL = (*prior.FULL, 960000, 996000, 1000000)


def sample(origins):
    """Same prefix, then a rotating stride and two stretches of complete coverage."""
    old = origins < PREFIX_TICKS
    keep = ((np.arange(len(origins)) % 47 == 0)
            | ((origins >= 474000) & (origins < 480000)) | (origins >= 978000))
    return np.concatenate([prior.sample(origins[old]), np.flatnonzero(~old & keep)])


def train(out, vision, discs, reverse):
    vectors, parents = prior.starting_pair(discs, reverse)
    tape = out/"stream"
    meta = json.loads((tape/"inputs.json").read_text())
    require(meta["order"] == list(ORDER) and meta["visits"] == 500 and meta["visit_ticks"] == 2000
            and meta["ticks"] == SAVES[-1] and meta["prefix"]["sha256"] == PREFIX,
            "Unexpected stream")
    archive(out/"parents.json", dict(parents=parents, new_seed=SEED), False)
    print(parents, flush=True)
    T.fit(out, vision, tape, name="Mixed", saves=SAVES, full=FULL, seed=SEED,
          initialize_pair=partial(prior.initialize, vectors=vectors), sample=sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "vision", "discs", "reverse"):
        parser.add_argument("--"+field, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))

"""Task 00408. Audit all patch choices, recompute all candidates and decode mixed grids."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cross_check
from folio_check import initial, require
import fourth_check
import shift_check

TICKS = tuple(range(850000, 1000001, 30000))
METHODS = ("Whole", "Mean", "Global", "Hard", "Soft", "Coarse", "Latent", "All")
SIZES = {"A": 896, "Discs": 1024, "Breakout": 1024}
BANK = "6a30d8a509764461c58a7b46152ebaf5625e367fd1944a00c48b3bce3cf78ec7"


def data(out, tick, w):
    """Require exactly the fields and row layouts used by the scorers."""
    n = SIZES[w]
    floats = dict(loss=(10,), local=(10, 8, 8), soft=(8, 8), global_weight=(),
                  pair=(2, 64, 64), codes=(2, 2, 64, 4, 4))
    byte = dict(ids=(2,), hard=(8, 8), coarse=(4, 4), all=(8, 8))
    byte.update({method: (64, 64) for method in METHODS})
    with np.load(out/"pred"/f"{tick}_{w}.npz", allow_pickle=False) as archive:
        require(set(archive.files) == set(floats) | set(byte), "Unexpected forecast fields")
        arrays = dict(archive)
    for k, shape in {**floats, **byte}.items():
        x = arrays[k]
        require(x.shape == (n, *shape) and x.dtype == (np.float32 if k in floats else np.uint8),
                f"Bad field {k} in {tick}/{w}")
        if k in floats:
            require(np.isfinite(x).all(), f"Nonfinite {k}")
    return arrays


def equal(actual, expected, key):
    np.testing.assert_array_equal(actual, expected, strict=True, err_msg=key)


def weight(a, b):
    # Runner up coefficient of a normalized inverse-error mixture.
    x, y = a+np.float32(1.e-6), b+np.float32(1.e-6)
    return x/(x+y)


def maps(loss, local):
    """Select two minima in model order, then ballot using only their own evidence."""
    require((loss >= 0).all() and (local >= 0).all(), "Negative observed MSE")
    np.testing.assert_allclose(local.mean((2, 3), dtype=np.float64), loss,
                               rtol=2.e-6, atol=1.e-10, err_msg="Inconsistent error maps")
    rows = np.arange(len(loss))
    best = loss.argmin(1)
    rest = loss.copy()
    rest[rows, best] = np.inf
    other = rest.argmin(1)
    pair = np.column_stack((best, other))
    a, b = local[rows, best], local[rows, other]

    def grid(x):
        left = x[:, :, ::2]+x[:, :, 1::2]
        return left[:, ::2]+left[:, 1::2]

    def vote(x, y):
        return np.where(x <= y, best[:, None, None], other[:, None, None]).astype(np.uint8)

    return dict(ids=pair.astype(np.uint8), hard=vote(a, b), coarse=vote(grid(a), grid(b)),
                soft=weight(a, b), global_weight=weight(loss[rows, best], loss[rows, other]),
                all=local.argmin(1).astype(np.uint8))


def expand(tile):
    return tile.repeat(64//tile.shape[1], 1).repeat(64//tile.shape[2], 2)


def runner(ids, choices):
    require(((choices == ids[:, 0, None, None]) | (choices == ids[:, 1, None, None])).all(),
            "Map selected a non-member")
    return choices == ids[:, 1, None, None]


def merge(codes, choice):
    """One Boolean grid of model positions controls all channels and both time slices."""
    return np.where(choice[:, None, None], codes[:, 1], codes[:, 0])


def byte(pixels):
    return np.rint(pixels*255).clip(0, 255).astype(np.uint8)


def check_maps(arrays, candidates):
    """Validate every non-latent output. All uses the ten original byte forecasts."""
    decisions = maps(arrays["loss"], arrays["local"])
    for key, expected in decisions.items():
        equal(arrays[key], expected, key)
    ids = decisions["ids"]
    a, b = arrays["pair"].transpose(1, 0, 2, 3)
    equal(byte(arrays["pair"]), candidates[np.arange(len(ids))[:, None], ids], "raw pair")
    equal(arrays["Whole"], byte(a), "single winner")
    equal(arrays["Mean"], byte((a+b)/2), "equal mixture")
    for arm, fraction in (("Soft", expand(decisions["soft"])),
                          ("Global", decisions["global_weight"][:, None, None])):
        equal(arrays[arm], byte(a*(1-fraction)+b*fraction), arm)
    for arm in ("Hard", "Coarse", "All"):
        index = expand(decisions[arm.lower()])
        rendered = np.take_along_axis(candidates, index[:, None], axis=1)[:, 0]
        equal(arrays[arm], rendered, arm)
    return decisions


def references():
    """Independently reconstruct input histories and per-object ground truth by recording."""
    pages, future, *_ = cross_check.letters("A")
    history = {"A": shift_check.pixels(pages.reshape(-1, 24, 16))}
    targets = {"A": shift_check.IDS[future[:, :, 6]].reshape(-1, 16), "Discs": []}
    discs = []
    for exam in cross_check.recordings():
        e, t = exam.regular()
        discs.append(exam.frames[e[:, None], t[:, None]+np.arange(-23, 1)])
        targets["Discs"].append(exam.things(e, t+8))
    history["Discs"] = np.concatenate(discs)
    history["Breakout"], targets["Breakout"] = fourth_check.open_cases()
    for w, n in SIZES.items():
        require(history[w].shape == (n, 24, 64, 64), f"Wrong {w} questions")
    return history, targets


class Source:
    """Read only the checksummed open subset of the vm-00391 archive."""
    def __init__(self, bank):
        self.bank = bank
        manifest = (bank/"SHA256RESULT").read_bytes()
        require(hashlib.sha256(manifest).hexdigest() == BANK, "Wrong source bank")
        self.hashes = {path: digest for digest, path in
                       (row.split("  ", 1) for row in manifest.decode().splitlines())}

    def checked(self, name):
        path = self.bank/"Cold"/name
        with path.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == self.hashes["Cold/"+name],
                    f"Wrong bank component {name}")
        return path

    def load(self, tick):
        state = json.loads(self.checked(f"state_{tick}.json").read_text())
        auto = json.loads(self.checked(f"test_{tick}.json").read_text())["Auto"]
        require(len(state["weights"]) == 10, "Wrong number of predictors")
        vectors, archives = [], []
        for key in state["weights"]:
            vector = np.load(self.checked(f"weights/{key}.npy"), allow_pickle=False)
            require(hashlib.sha256(vector).hexdigest() == key, "Swapped predictor")
            vectors.append(vector)
            with np.load(self.checked(f"forecasts/{key}.npz"), allow_pickle=False) as f:
                archives.append(dict(f))
        return auto, vectors, archives


class Audit:
    def __init__(self, bank: Path, vision: Path, histories):
        self.source = Source(bank)
        self.model = initial(vision).cuda()
        self.inputs = {}
        for w, history in histories.items():
            self.inputs[w] = []
            for chunk in torch.from_numpy(history).split(64):
                frames = chunk.cuda()
                full = self.model.codes(frames)
                masked = frames.clone()
                masked[:, 16:] = 255-masked[:, 16:]
                prefix = self.model.codes(masked)[:, :4].contiguous()
                require(torch.equal(prefix, full[:, :4]), "Evidence crossed the history split")
                self.inputs[w].append((prefix, frames[:, 16:].float()/255, full))

    def replay(self, w, arrays, vectors, candidates):
        """Regenerate even unused predictions. Check unrounded selected pairs and codes."""
        network = self.model.predictor
        horizon = 6 if w == "A" else 7
        for i, vector in enumerate(vectors):
            torch.nn.utils.vector_to_parameters(torch.from_numpy(vector).cuda(),
                                                network.parameters())
            for j, (prefix, target, full) in enumerate(self.inputs[w]):
                s = slice(j*64, (j+1)*64)
                predicted = self.model.paint(prefix[:, -1:]+network.ahead_block(prefix))
                e = (predicted-target).square()
                local = e.view(64, 8, 8, 8, 8, 8).mean((1, 3, 5))
                equal(arrays["local"][s, i], local.cpu().numpy(), "observed patch MSE")
                equal(arrays["loss"][s, i], e.mean((1, 2, 3)).cpu().numpy(), "observed MSE")
                z = full[:, -1:]+network.ahead_block(full)
                image = self.model.paint(z)[:, horizon].cpu().numpy()
                equal(candidates[s, i], byte(image), "original open image")
                rows, roles = np.where(arrays["ids"][s] == i)
                equal(arrays["pair"][s][rows, roles], image[rows], "unrounded image")
                equal(arrays["codes"][s][rows, roles], z.cpu().numpy()[rows], "raw codes")

    def verify(self, w, arrays, vectors, archived, auto):
        images = np.stack([a[w+"_pixels"] for a in archived], axis=1)
        equal(arrays["loss"], np.stack([a[w+"_loss"] for a in archived], axis=1), "original MSE")
        choices = check_maps(arrays, images)
        require(np.bincount(choices["ids"][:, 0], minlength=10).tolist() == auto["choice"][w],
                "Whole usage differs from vm-00391 Auto")
        self.replay(w, arrays, vectors, images)
        mask = runner(choices["ids"], choices["coarse"])
        z = merge(arrays["codes"], mask)
        horizon = 6 if w == "A" else 7
        for j, chunk in enumerate(torch.from_numpy(z).split(64)):
            decoded = self.model.paint(chunk.cuda())[:, horizon].cpu().numpy()
            equal(arrays["Latent"][64*j:64*(j+1)], byte(decoded), "mixed latent decoding")
        return choices

"""Task 00280. Read-only CPU checks of streams, optimizer isolation and open forecasts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import priming_data as data
from priming_model import Adam, Branches
from priming_cache import grid
from folio_eval import decode
from folio_train import initial
import cross_discs


ARMS = ("Plain", "Clock", "Trace", "Routed", "Primed", "Random")
POLICIES = ("Uniform", "UniformMasked", "Gated", "GatedMasked")
SAVES = (0, 500, 3000, 6000, 12000, 24000)
BRANCH = ("up", "bias", "down")
HEAD = ("head", "offset")
ROUTE = ("successor", "sense.weight", "sense.bias")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(folder, name):
    return torch.load(folder/(name+".pt"), weights_only=True, map_location="cpu", mmap=True)


def trace_check(trace, name, rows):
    require(trace.shape == (rows, 10) and trace.dtype == torch.float32 and
            torch.isfinite(trace).all() and (trace >= 0).all(), f"{name} trace")
    gains, votes = trace[:, 2:6], trace[:, 6:]
    require((gains.sum(1)-1).abs().max() < 1e-5, f"{name} weights")
    require(((votes == 0) | (votes == 1)).all() and (votes.sum(1) == 2).all(),
            f"{name} votes")
    if name.startswith("Uniform") or name in ("Plain", "Clock", "Trace"):
        require((gains == .25).all(), f"{name} mixture")
    else:
        # Allow a tie between the second and third contributors.
        weakest = gains.masked_fill(votes == 0, 2).amin(1)
        strongest = gains.masked_fill(votes == 1, 0).amax(1)
        require((weakest >= strongest).all(), f"{name} selection")
    return votes


def compare(prev, state, name, steps, votes):
    """Rebuild the increments since the preceding save, including zero at each fork."""
    adapting = name in POLICIES
    route = steps if name in ("Routed", "Primed", "Gated", "GatedMasked") else 0
    branches = votes.sum(0) if name.endswith("Masked") else torch.full((4,), steps)
    require(set(prev["model"]) == set(state["model"]) and
            set(prev["adam"]) == set(state["adam"]), "Unexpected checkpoint fields")
    for param in ("ticks", "decay"):
        require(torch.equal(prev["model"][param], state["model"][param]), f"{name} {param}")
    for k in (*BRANCH, *HEAD, *ROUTE):
        inc = branches if k in BRANCH else torch.tensor([steps*adapting if k in HEAD else route])
        before = [prev["model"][k], *prev["adam"][k]]
        after = [state["model"][k], *state["adam"][k]]
        require(torch.equal(before[-1].flatten()+inc, after[-1].flatten()), f"{name} {k} clock")
        for old, new in zip(before, after, strict=True):
            require(old.shape == new.shape and old.dtype == new.dtype and torch.isfinite(new).all(),
                    f"{name} {k} invalid state")
            frozen = inc == 0
            if frozen.any():
                require(torch.equal(old.reshape(len(inc), -1)[frozen], new.reshape(len(inc), -1)[frozen]),
                        f"{name} {k} frozen state changed")


def training(folder):
    initial = Branches("cpu")
    zero = dict(model=initial.state_dict(), adam=Adam(initial).state)
    for stage, names, rows, batch in (("calibrate", ARMS, 30000, 10),
                                     ("continue", POLICIES, 24000, 1)):
        adapting = stage == "continue"
        order = (torch.arange(rows) if adapting else
                 torch.randperm(rows, generator=torch.Generator().manual_seed(280)))
        sha = hashlib.sha256(order.numpy()).hexdigest()
        info = json.loads((folder/f"{stage}.json").read_text())
        require((info["stage"], info["batch"], info["rows"], info["order"]) ==
                (stage, batch, rows, sha), f"{stage} schedule")
        for name in names:
            trace = load(folder, name+"_trace")
            choices = trace_check(trace, name, rows//batch)
            prev, first = (load(folder, "Primed") if adapting else zero), 0
            for t in SAVES if adapting else (rows,):
                label = f"{name}_{t}" if adapting else name
                state = load(folder, label)
                require((state["name"], state["batch"], state["rows"], state["order"]) ==
                        (label, batch, t, sha), f"{label} schedule")
                last = t//batch
                compare(prev, state, name, last-first, choices[first:last])
                prev, first = state, last
            print(name, len(trace), "steps, top-two counts", choices.sum(0).int().tolist(), flush=True)


def inputs(out, cache, codec, predictor):
    """Regenerate streams, hash the raw inputs and check sampled cache entries."""
    data.disjoint()
    manifest = json.loads((cache/"manifest.json").read_text())
    require(manifest == json.loads((out/"manifest.json").read_text()), "Changed input manifest")
    test = {}
    shapes = dict(z=(6,16,64), clock=(2,), route=(16,64), p=(16,128), h=(16,384))
    for kind in ("A", "D", "O", "Discs", "new"):
        for train in (True, False):
            if kind == ("Discs" if train else "new"):
                continue
            name = ("train_" if train else "test_")+kind
            saved = load(cache, name)
            source = data.train(kind) if train else (data.test(kind)[0],)
            expected = shapes | (dict(target=(16,128), pixels=(8,64,64)) if train else {})
            require(set(expected) == set(saved), f"Unexpected inputs in {name}")
            digest, n = hashlib.sha256(), 0
            for raw in source:
                digest.update(raw)
                if train:
                    require(np.array_equal(raw[:, 24:], saved["pixels"][n:n+len(raw)].numpy()),
                            f"{name} training pixels")
                if n == 0:
                    sample = torch.from_numpy(raw[:4])
                n += len(raw)
            require(manifest[name] == dict(n=n, sha256=digest.hexdigest()), f"{name} input digest")
            for k, shape in expected.items():
                require(saved[k].shape == (n,*shape), f"{name} {k} shape")
            z = codec.codes(sample[:, :24])
            p = z[:, -1:] + predictor.ahead_block(z)
            torch.testing.assert_close(z.flatten(3).transpose(2,3), saved["z"][:4], atol=.001, rtol=.001)
            torch.testing.assert_close(p, grid(saved["p"][:4]), atol=.005, rtol=.005)
            if train:
                torch.testing.assert_close(codec.codes(sample[:, 24:]), grid(saved["target"][:4]),
                                           atol=.001, rtol=.001)
            else:
                test[kind] = saved
            print("Matched", name, n, flush=True)
    return test


def read(images):
    cells = np.broadcast_to(np.arange(16), (len(images), 1, 16))
    return decode(images[:, None], cells)[0][:, 0]


def recount(pages, truth):
    ya, yd, yo = truth
    mask = ya != yd
    a = read(pages["A"][:, 0]) == ya
    d = read(pages["D"][:, 0]) == yd
    later = ((read(pages["A"][:128, 1]) == ya[:128]) &
             (read(pages["D"][:128, 1]) == yd[:128]))
    both = (a & d)[mask].reshape(7, 1907)
    order = (read(pages["O"]) == yo).reshape(256, 2, 16).all(1)
    food = cross_discs.read(np.arange(1024), pages["Discs"])["food"]
    counts = {k: dict(hits=int(x.sum()), n=int(x.size)) for k, x in
              dict(A=a, D=d, joint=both, age0=both[0], age0_8=later[mask[:128]],
                   other=both[1:], order=order).items()}
    counts["Discs"] = dict(hits=int(food["hits"].sum()), n=int(food["n"].sum()))
    return {k: 100*v["hits"]/v["n"] for k,v in counts.items()} | dict(counts=counts)


def forecasts(out, parent, codec, test):
    summary = json.loads((out/"summary.json").read_text())
    truth = [read(data.test(k)[1][:, 6]) for k in ("A","D","O")]
    with np.load(out/"pages/Original.npz") as orig, np.load(parent/"Run/48000.npz") as ref:
        for key in ("A","D"):
            np.testing.assert_array_equal(orig[key][:, 0], ref[key].reshape(-1,64,64), strict=True)
        np.testing.assert_array_equal(orig["Discs"], ref["Discs"], strict=True)
        require(recount(orig, truth) == summary["calibration"]["Original"], "Changed Original scores")
    def net(name):
        model = Branches("cpu")
        model.load_state_dict(load(out/"Run", name)["model"])
        return model
    primed = net("Primed")
    for name in ("Primed", *POLICIES):
        policy = None if name == "Primed" else name
        label = name if policy is None else name+"_24000"
        model = net(label)
        for restored in ((False, True) if policy else (False,)):
            file = label+("_restored" if restored else "")
            section = "restored" if restored else "retention"
            row = summary[section][name]["24000"] if policy else summary["calibration"][name]
            with np.load(out/"pages"/(file+".npz")) as archive:
                pages = dict(archive)
            require(recount(pages, truth) == row, f"{file} scores")
            for kind, values in test.items():
                ids = [0,1,len(values["p"])//2,len(values["p"])-1]
                x = {k:v[ids] for k,v in values.items()}
                kwargs = dict(fixed=primed.votes(x["z"], True)) if restored else dict(policy=policy)
                y = model(x, "Primed", **kwargs)[0]
                pixels = (255*codec.paint(grid(y))).round().clamp(0,255).numpy()
                view = pixels[:, 6:] if kind in ("A","D") else pixels[:, 6 if kind=="O" else 7]
                require(np.sqrt(np.mean((view-pages[kind][ids])**2)) < .5, f"{file} {kind} forecast")
            print("Verified counts and sampled CPU forecasts", file, flush=True)


@torch.inference_mode()
def audit(out, cache, parent, vision):
    training(out/"Run")
    checkpoint = parent/"Run/48000.pt"
    require(hashlib.sha256(checkpoint.read_bytes()).hexdigest() ==
            "c6e442c0afa30baf20c2601a10f36640dde5bcb979ba75415817cddb8902f90f", "Wrong fork")
    codec, predictor = initial(vision, "cpu")
    torch.nn.utils.vector_to_parameters(load(parent/"Run", "48000")["weights"], predictor.parameters())
    test = inputs(out, cache, codec, predictor)
    forecasts(out, parent, codec, test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("out", "cache", "parent", "vision"):
        parser.add_argument("--"+option, type=Path, required=True)
    audit(**vars(parser.parse_args()))

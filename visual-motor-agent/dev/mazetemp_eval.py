"""Task 00464. Frozen vm448 evaluation. Share only identical histories across temperatures."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import eight
from eight_eval import load
from folio_eval import archive
import mazecursor as maze
from mazetemp import BUDGET, N, PARENT, TEMPS, choose, parent_file
from priming_audit import require
import square_world as strip
from stream_live import save

CHUNK, BATCH = 600, 256
DEST = np.column_stack((np.array(maze.ADJ, np.int64), np.arange(36)))


def render(boards, actions, lamps):
    """Draw only observed outcomes. Match mazecursor.frame including the lamp noise."""
    c, g, masks = boards.T
    pixels = strip.boards()[c, g]
    for j in range(36):
        y, x = 17+8*(j//6), 9+8*(j % 6)
        pixels[(masks & (1 << j)) != 0, y:y+7, x:x+7] = 122
    for a, x in enumerate(strip.X):
        pixels[actions == a, 4:12, x:x+8] = lamps[actions == a]
    return pixels


def step(c, g, masks, actions):
    dest = DEST[c, actions]
    hit = (c == g) & (actions == 4)
    return np.where((masks & (1 << dest)) == 0, dest, c), hit


def batched(op, x):
    """Fixed forward shape, including the last partial group. No batch normalization."""
    parts = []
    for chunk in x.split(BATCH):
        n = len(chunk)
        if n < BATCH:
            chunk = torch.cat((chunk, chunk[:1].expand(BATCH-n, *chunk.shape[1:])))
        parts.append(op(chunk)[:n])
    return torch.cat(parts)


def intensities(frames):
    return torch.stack([frames[:, 4:12, x:x+8].sum((1, 2), dtype=torch.int32)
                        for x in strip.X], dim=1)


class Reader:
    """Cache each 4-frame code until it leaves the 24-frame sliding history."""
    def __init__(self, codec, net, history, audit=False):
        self.codec, self.net = codec, net
        # There are 21 distinct contiguous four-frame clips in a 24-frame history.
        self.frames = history
        clips = history.unfold(1, 4, 1).movedim(-1, 2).reshape(-1, 4, 64, 64)
        self.codes = batched(self.encode, clips).view(len(history), 21, 64, 4, 4)
        self.audit = audit
        self.max_difference = 0

    def encode(self, clips):
        return self.codec.codes(clips)[:, 0]

    def first(self, codes):
        future = codes[:, -1:]+self.net.ahead_block(codes)
        # The decoder handles each four-frame code independently.
        return (255*self.codec.paint(future[:, :1])[:, 0]).round().clamp(0, 255).byte()

    def read(self):
        images = batched(self.first, self.codes[:, ::4].contiguous())
        if self.audit:
            reference = eight.forecast(self.codec, self.net, self.frames[:8])[:, 0]
            delta = (images[:len(reference)].short()-reference.short()).abs().max().item()
            require(delta <= 1, "Cached forward pass differs from full vm448 forecast")
            self.max_difference = max(self.max_difference, delta)
        return intensities(images).cpu().numpy().astype(np.uint16)

    def advance(self, parents, feedback):
        index = torch.as_tensor(parents, device=self.frames.device)
        observed = torch.as_tensor(feedback, device=self.frames.device)
        self.frames = torch.cat((self.frames[index, 1:], observed[:, None]), dim=1)
        latest = batched(self.encode, self.frames[:, -4:].contiguous())
        self.codes = torch.cat((self.codes[index, 1:], latest[:, None]), dim=1)


def empty(n):
    shape = (len(TEMPS), n)
    return dict(actions=np.full((*shape, BUDGET), -1, np.int8),
                after=np.full((*shape, BUDGET), -1, np.int8),
                totals=np.zeros((*shape, BUDGET, 5), np.uint16),
                hit=np.zeros(shape, np.int16))


def play(reader, inputs, dest):
    """Run each maze until success or timeout. Split prefixes as soon as commands differ."""
    starts = inputs["starts"]
    temps = np.array(list(TEMPS.values()))
    arm, trial = np.indices((len(temps), len(starts))).reshape(2, -1)
    c, g, wall = starts[trial].T
    branches = trial
    count = 0
    for tick in range(BUDGET):
        scores = reader.read()
        count += len(scores)
        totals = scores[branches]
        actions = choose(totals, temps[arm], inputs["uniform"][trial, tick])
        after, hit = step(c, g, wall, actions)
        dest["actions"][arm, trial, tick] = actions
        dest["after"][arm, trial, tick] = after
        dest["totals"][arm, trial, tick] = totals
        dest["hit"][arm[hit], trial[hit]] = tick+1
        if tick == BUDGET-1 or hit.all():
            break
        keep = ~hit
        arm, trial, c, g, wall = (v[keep] for v in (arm, trial, after, g, wall))
        # A branch belongs to exactly one trial. For a given branch and choice, feedback
        # is identical since lamp noise depends only on trial and tick.
        children, first, branches = np.unique(5*branches[keep]+actions[keep],
                                              return_index=True, return_inverse=True)
        boards = np.column_stack((c[first], g[first], wall[first]))
        feedback = render(boards, children % 5, inputs["lights"][trial[first], 24+tick])
        reader.advance(children//5, feedback)
    return count


@torch.inference_mode()
def evaluate(out, parent, vision):
    torch.use_deterministic_algorithms(True)
    path = parent_file(parent, "demo/weights/1000000.npy")
    weights = np.load(path, allow_pickle=False)
    digest = hashlib.sha256(weights).hexdigest()
    with np.load(parent_file(parent, "demo/optimizer/1000000.npz"), allow_pickle=False) as state:
        require(int(state["steps"]) == 999993, "Incomplete training")
        np.testing.assert_array_equal(weights, state["weights"], strict=True)
    codec, net = eight.initial(vision, "cuda")
    vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
    fixed = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    require(all(not m.training and all(not p.requires_grad for p in m.parameters())
                for m in (codec, net)), "Expected frozen model")
    data = load(out/"inputs.npz")
    require(len(data["starts"]) == N, "Incomplete input grid")
    results = empty(N)
    total, largest = 0, 0
    start = time.monotonic()
    for offset in range(0, N, CHUNK):
        sl = slice(offset, offset+CHUNK)
        inputs = {k: v[sl] for k, v in data.items()}
        n = len(inputs["starts"])
        frames = render(inputs["past"].reshape(-1, 3), inputs["commands"].reshape(-1),
                        inputs["lights"][:, :24].reshape(-1, 8, 8)).reshape(n, 24, 64, 64)
        reader = Reader(codec, net, torch.from_numpy(frames).cuda(), audit=True)
        total += play(reader, inputs, {key: values[:, sl] for key, values in results.items()})
        largest = max(largest, reader.max_difference)
        del reader
        check_base(codec, fixed)
        np.testing.assert_array_equal(parameters_to_vector(net.parameters()).cpu().numpy(), weights,
                                      strict=True)
        print("completed", offset+n, "mazes per arm", total, "distinct decisions",
              "max pixel difference", largest, "seconds", round(time.monotonic()-start, 2), flush=True)
    dest = out/"run"
    dest.mkdir(exist_ok=True)
    for i, name in enumerate(TEMPS):
        rows = {k: v[i] for k, v in results.items()}
        rows["weights_sha256"] = np.array(digest)
        save(dest/f"{name}.npz", rows)
    config = dict(parent=PARENT, weights_sha256=digest, vision=eight.VISION, trials=N,
                  budget=BUDGET, temperatures=TEMPS, batch=BATCH, chunk=CHUNK, updates=0,
                  max_pixel_difference=largest, shared_predictions=total,
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    archive(out/"config.json", config, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "parent", "vision"):
        parser.add_argument("--"+field, type=Path, required=True)
    evaluate(**vars(parser.parse_args()))

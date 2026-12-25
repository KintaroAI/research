"""Task 00449. Draw from the frozen student's action scores on matched post-click trials."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from correction_model import check_base
import cursor_eval as play
import cursorblock_world as world
from cursorfade_train import ALPHA, Familiarity, winner
from cursorfork import ARMS as STUDENTS, LIMIT
from cursorfork_eval import initial, scores
from cursorsoft import AGE, PARENT, SEED, TAPES, TEMP, reference
from cursortemp_train import draw
from priming_audit import require
from ratecontrol_check import manifest, verified
from stream_live import save


def sampled(inputs, visits, predict, uniform):
    """Render only trajectories actually taken. The next input includes the sampled command."""
    n = len(inputs["starts"])
    require(uniform.shape == (n, LIMIT), "Incomplete sampling tape")
    history = initial(inputs, True)
    boards = np.full((n, LIMIT+1, 3), -1, np.int16)
    boards[:, 0] = inputs["starts"]
    hit = np.zeros(n, np.int16)
    actions, proposed, greedy = np.zeros((3, n, LIMIT), "S1")
    brightness, familiarity = np.zeros((2, n, LIMIT, 5), np.float64)
    memory = [Familiarity() for _ in range(n)]
    trace = hashlib.sha256()
    for t in range(LIMIT):
        active = np.flatnonzero(hit == 0)
        if not len(active):
            break
        batch = history[active]
        trace.update(batch)
        brightness[active, t] = predict(batch)
        for j, i in enumerate(active):
            c, g, b = map(int, boards[i, t])
            key = batch[j, -1].tobytes()
            raw = brightness[i, t]
            levels = memory[i].observe(key, t+1)
            familiarity[i, t] = levels
            adjusted = raw-ALPHA*levels if visits else raw
            proposed[i, t] = winner(raw)
            greedy[i, t] = winner(adjusted)
            chosen = draw(adjusted, TEMP, uniform[i, t])
            actions[i, t] = chosen
            new = world.move(c, chosen, b)
            boards[i, t+1] = new, g, b
            if chosen == "C" and c == g:
                hit[i] = t+1
            elif t+1 < LIMIT:
                image = world.draw(new, g, b)
                memory[i].record(key, chosen, image.tobytes())
                history[i, :16] = batch[j, 8:]
                history[i, 16:20] = world.signal(c, g, b, chosen, inputs["lights"][i, t])
                history[i, 20:] = image
    return dict(boards=boards, hit=hit, actions=actions, proposed=proposed, greedy=greedy, uniform=uniform,
                brightness=brightness, familiarity=familiarity, history_sha256=np.array(trace.hexdigest()))


def matched(rows, greedy):
    """The two policies must see the same prediction up to their first different action."""
    proposed = np.tile(greedy["actions"], (TAPES, 1))
    same = np.cumsum(rows["actions"] != proposed, axis=1)
    common = same-(rows["actions"] != proposed) == 0
    np.testing.assert_array_equal(rows["greedy"][common], proposed[common])
    for k in ("brightness", "familiarity"):
        np.testing.assert_array_equal(rows[k][common], np.tile(greedy[k], (TAPES, 1, 1))[common])


@torch.inference_mode()
def run(out, parent, fork, vision):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original card")
    files = manifest(parent, PARENT)
    codec, net = play.initial(vision, "cuda")
    fixed = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    for arm in STUDENTS:
        dest = out/"pilot"/arm
        dest.mkdir(parents=True, exist_ok=True)
        path = verified(parent, files, f"arms/{arm}/weights/{AGE}.npy")
        vector_to_parameters(torch.from_numpy(np.load(path, allow_pickle=False)).cuda(), net.parameters())
        original = {k: v.cpu().clone() for k, v in net.state_dict().items()}
        with np.load(reference(fork, f"{arm}/grid/inputs.npz"), allow_pickle=False) as f:
            data = {k: np.concatenate([f[k]]*TAPES, axis=0) for k in ("starts", "past", "lights")}
        u = np.random.default_rng(SEED).random((len(data["starts"]), LIMIT))
        for mode in ("carry_off", "carry_on"):
            result = sampled(data, mode.endswith("_on"), lambda batch: scores(batch, codec, net), u)
            check_base(codec, fixed)
            check_base(net, original)
            with np.load(reference(fork, f"{arm}/grid/{mode}.npz"), allow_pickle=False) as greedy:
                matched(result, greedy)
            save(dest/f"{mode}.npz", result)
            print(arm, mode, "matched, hits", np.count_nonzero(result["hit"]),
                  "changes", np.count_nonzero(result["greedy"] != result["actions"]), flush=True)
        del data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "fork", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))

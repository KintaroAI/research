"""Task 00409. Check the motion streams and score-ready predictions at all eight times."""
import hashlib
import json

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from cliptime import collect, expand
from cliptime_eval import byte
from folio_check import require
from folio_eval import archive
import motiontime as M


def verify(folder, info, tick):
    vector = np.load(folder/f"weights_{tick}.npy", allow_pickle=False)
    record = info["saves"][str(tick)]
    require(vector.shape == (info["predictor"],) and vector.dtype == np.float32
            and np.isfinite(vector).all() and hashlib.sha256(vector).hexdigest() == record["sha256"]
            and record["steps"] == M.updates(tick), "Wrong saved predictor")
    return torch.from_numpy(vector).cuda()


@torch.inference_mode()
def evaluate(out, bank, vision):
    torch.use_deterministic_algorithms(True)
    for world, number in M.PARENTS.items():
        base = out/world
        frames, meta = M.tape(world)
        np.testing.assert_array_equal(frames, np.load(base/"frames.npy", mmap_mode="r"), strict=True)
        require(json.loads(json.dumps(meta)) == json.loads((base/"inputs.json").read_text()), "Tape mismatch")
        h, y = M.READERS[world].cases()
        require(h.shape == (1024, 24, 64, 64) and y.shape == (1024, 8, 64, 64), "Open layout")
        key, vector, reference = M.parent(bank, number)
        with np.load(reference, allow_pickle=False) as raw:
            parent = raw[world+"_pixels"]
        for group in M.FORMATS:
            folder = base/f"g{group}"
            info = json.loads((folder/"info.json").read_text())
            require(info["world"] == world and info["parent"] == key and info["group"] == group
                    and info["frames"] == meta["sha256"] and info["ticks"] == list(M.TICKS)
                    and info["predictor"] == 2699200+(8//group-2)*192, "Changed inputs")
            codec, net = M.start(vision, vector, group)
            codes = [codec.codes(a) for a in torch.from_numpy(h).cuda().split(64)]
            for tick in M.TICKS:
                saved = verify(folder, info, tick)
                if tick == 0:
                    require(torch.equal(saved, parameters_to_vector(net.parameters())), "Wrong start")
                vector_to_parameters(saved, net.parameters())
                result = [byte(collect(codec.paint(z[:, -1:]+net.ahead_block(z)), group))
                          for z in codes]
                images = np.concatenate(result)
                if tick == 0 and group == 4:
                    np.testing.assert_array_equal(images[:, 7], parent, strict=True)
                    print("Matched all 1024 original +8 images", world, number, flush=True)
                archive(folder/f"forecast_{tick}.npy", images, False)
                print(world, group, tick, hashlib.sha256(images).hexdigest(), flush=True)
            # Future images enter only the reconstruction control.
            control = []
            for x in torch.from_numpy(y).cuda().split(64):
                packed = expand(x, group)
                require(torch.equal(packed[:, ::4//group], x), "Wrong packing")
                control.append(byte(collect(codec.paint(codec.codes(packed)), group)))
            archive(folder/"reconstruction.npy", np.concatenate(control), False)


if __name__ == "__main__":
    evaluate(**vars(M.arguments()))

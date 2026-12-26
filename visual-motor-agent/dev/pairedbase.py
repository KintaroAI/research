"""Task 467. Restore only the verified paired codec and initialize a fresh predictor."""
import hashlib

import torch

import eight
import latent_wm
import printed_train
from priming_audit import require


VISION = 'cd2fddedf0d075fe15c4a32ecaf30372d21817398f62ea8c8ef524b8605bae98'


def initial(vision, device):
    path = vision/'vision_20000.pt'
    require(hashlib.sha256(path.read_bytes()).hexdigest() == VISION, "Expected vm451 adapted vision")
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        codec = printed_train.vision("cpu")
        data = torch.load(path, map_location="cpu", weights_only=True)
        codec.load_state_dict(data.pop("state"))
        require(data == dict(arm="Paired", tick=20000, source=eight.VISION,
                             model=codec.cfg), "Unexpected vision metadata")
        torch.set_rng_state(torch.Generator().manual_seed(eight.SEED).get_state())
        net = latent_wm.Model(codec.cfg).predictor
        weights = torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy()
        require(hashlib.sha256(weights).hexdigest() == eight.RANDOM, "Expected vm445 random start")
    return codec.eval().requires_grad_(False).to(device), net.eval().requires_grad_(False).to(device)

"""Task 00461. Frozen video reconstruction with one causal anchor and no generator."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import numpy as np
import torch

import cursorblock_world as world
import eight
from eight_eval import render
from priming_audit import require
import square_world
from stream_live import save

REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"
FILES = {"config.json": "f0c1cc1d7decb5badc384f54691746a27a9aeff49f7ebca974e583389342d527",
         "diffusion_pytorch_model.safetensors": "d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793"}
PROBE = "f35c476e8da2ec0fd1321534978b149285380f7473539ea419e78ac1fbe657b2"
SHORT = "e9baf3e5491edd25591ad651006c881d8d30c0fca69876c76d06a1048dc060b7"
BATCH = 8


def check(path, digest):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == digest, f"Changed {path.name}")
    return path


def files(folder, download=False):
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = folder/name
        if download and not path.exists():
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(f"https://huggingface.co/{REPO}/resolve/{REVISION}/vae/{name}", part)
            check(part, digest).rename(path)
        check(path, digest)


def anchor(states):
    result = square_world.boards()[states[:, 0], states[:, 1]]
    for image, previous in zip(result, states, strict=True):
        for block in previous[2:]:
            if block >= 0:
                world.paint(image, int(block))
    return result


def probes(stream, vision):
    with np.load(check(stream/"eval/probes.npz", PROBE), allow_pickle=False) as z:
        previous = z["previous"]
        past = render(previous[:, 1:], z["prior_actions"], z["prior_lights"])
        series = np.concatenate((past, z["target"]), 1)
        keys = np.concatenate((z["prior_actions"], z["teacher"]), 1)
        yield "Warm", dict(anchor=anchor(previous[:, 0]), target=series, source=series, actions=keys)
    with np.load(check(vision/"samples.npz", SHORT), allow_pickle=False) as z:
        for name, sigma in (("Clean", 0), ("Noisy", 25)):
            yield name, dict(anchor=anchor(z["starts"][:, 0]), target=z["Speckled_0"],
                             source=z[f"Speckled_{sigma}"], actions=z["actions"])


def video(first, source):
    require(source.shape[1] % 4 == 0, "Expected complete groups of four")
    x = torch.cat([first[:, None], source], 1).float()/127.5-1.
    return x[:, None].expand(-1, 3, -1, -1, -1).contiguous()


def grayscale(rgb):
    require(rgb.ndim == 5 and rgb.shape[1] == 3 and rgb.shape[2] % 4 == 1,
            "Missing RGB anchor or incomplete video")
    return ((rgb[:, :, 1:].mean(1)+1)*127.5).round().clamp_(0, 255).byte()


def forward(name, model, x):
    if name == "Wan":
        z = model.encode(x).latent_dist.mode()
        rgb = model.decode(z).sample
        y = grayscale(rgb)
        shape = (len(x), 16, 1+x.size(2)//4, 8, 8)
        raw = rgb
    else:
        z = model.codes(x)
        raw = model.paint(z)
        y = (raw*255).round().clamp_(0, 255).byte()
        shape = (len(x), x.size(1)//4, 64, 4, 4)
    require(z.shape == shape, "Unexpected latent dimensions")
    return y, z, raw


def timed(name, model, x):
    torch.cuda.synchronize()
    start = time.perf_counter()
    y, z, raw = forward(name, model, x)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    require(torch.isfinite(z).all() and torch.isfinite(raw).all(), "Nonfinite output")
    return y, z, elapsed


@torch.inference_mode()
def run(out, stream, vision, wan):
    import diffusers
    from diffusers import AutoencoderKLWan
    files(wan)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    out.mkdir(exist_ok=True, parents=True)
    moving, _ = eight.initial(vision, "cuda")
    pretrained = AutoencoderKLWan.from_pretrained(wan, local_files_only=True, use_safetensors=True,
                                                low_cpu_mem_usage=False).eval().requires_grad_(False).cuda()
    models = dict(Moving=moving, Wan=pretrained)
    params = {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}
    require(all(not m.training and not any(p.requires_grad for p in m.parameters())
                for m in models.values()), "Unfrozen weights")
    info = dict(revision=REVISION, files=FILES, moving=eight.VISION, params=params, batch=BATCH,
                diffusers=diffusers.__version__, torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                cuda=torch.version.cuda, precision="float32", timing_ms={})
    print(params, flush=True)
    for case, data in probes(stream, vision):
        x, first = [torch.from_numpy(data[k]).cuda() for k in ("source", "anchor")]
        times, delta = {}, []
        for key, model in models.items():
            inputs = video(first, x) if key == "Wan" else x
            decoded, timings = [], []
            for i, batch in enumerate(inputs.split(BATCH)):
                if not i:
                    forward(key, model, batch)
                y, z, elapsed = timed(key, model, batch)
                if len(batch) == BATCH:
                    timings.append(elapsed*1000)
                if case == "Warm" and key == "Wan":
                    prefix = model.encode(batch[:, :, :25].contiguous()).latent_dist.mode()
                    require(prefix.shape == z[:, :, :7].shape, "Wrong observed prefix")
                    delta.append((prefix-z[:, :, :7]).abs().amax().item())
                decoded.append(y.cpu().numpy())
            data[key] = np.concatenate(decoded)
            require(data[key].shape == data["target"].shape, "Frame alignment mismatch")
            times[key] = dict(median=float(np.median(timings)), samples=len(timings), codes=list(z.shape[1:]))
            print(case, key, times[key], flush=True)
        if delta:
            info["prefix_max_abs"] = max(delta)
            print("Wan latent prefix max difference", max(delta), flush=True)
        save(out/f"{case}.npz", data)
        info["timing_ms"][case] = times
    (out/"run.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wan", type=Path, required=True)
    ap.add_argument("--fetch", action="store_true")
    for arg in ("out", "stream", "vision"):
        ap.add_argument("--"+arg, type=Path)
    a = ap.parse_args()
    if a.fetch:
        files(a.wan, download=True)
    else:
        run(a.out, a.stream, a.vision, a.wan)

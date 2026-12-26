"""Task 00461. Recheck a batch per condition at the recorded precision with cached weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import eight
from priming_audit import require
import wanboard as experiment


@torch.inference_mode()
def replay(out, vision, wan):
    import diffusers

    experiment.files(wan)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    moving, _ = eight.initial(vision, "cuda")
    model = diffusers.AutoencoderKLWan.from_pretrained(
        wan, use_safetensors=True, local_files_only=True, low_cpu_mem_usage=False
    ).requires_grad_(False).eval().cuda()
    meta = json.loads((out/"run.json").read_text())
    require(meta["revision"] == experiment.REVISION and meta["files"] == experiment.FILES
            and meta["diffusers"] == diffusers.__version__, "Unexpected release or model")
    for label in ("Warm", "Clean", "Noisy"):
        with np.load(out/f"{label}.npz", allow_pickle=False) as data:
            # Preserve the original batch shapes, including the four-row tail.
            # Changing the batch size can change which side of a byte boundary
            # an FP32 convolution result lands on.
            n, size = len(data["source"]), meta["batch"]
            ranges = [np.arange(size)]
            if n % size:
                ranges.append(np.arange(n-n%size, n))
            for idx in ranges:
                x = torch.from_numpy(data["source"][idx]).cuda()
                anchor = torch.from_numpy(data["anchor"][idx]).cuda()
                ref = moving.paint(moving.codes(x))
                direct = ref.mul(255).round().clamp_(0, 255).byte()
                np.testing.assert_array_equal(direct.cpu().numpy(), data["Moving"][idx], strict=True)
                # Build a genuine RGB tensor independently of the original preprocessing helper.
                video = torch.cat((anchor[:, None], x), dim=1).float().div(127.5).sub(1)
                video = torch.stack([video]*3, dim=1)
                latent = model.encode(video).latent_dist.mean
                rgb = model.decode(latent).sample
                pred = ((rgb.mean(1)+1)*127.5).round().clamp_(0, 255).byte()
                np.testing.assert_array_equal(pred[:, 1:].cpu().numpy(), data["Wan"][idx], strict=True)
                if label == "Warm":
                    short = model.encode(video[:, :, :25].contiguous()).latent_dist.mean
                    delta = (short-latent[:, :, :7]).abs().amax().item()
                    require(delta <= meta["prefix_max_abs"], "Prefix exceeds recorded discrepancy")
                    print("Maximum causal prefix discrepancy", delta)
                print(label, "matched both models on every pixel for rows", idx, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "wan"):
        ap.add_argument("--"+name, type=Path, required=True)
    replay(**vars(ap.parse_args()))

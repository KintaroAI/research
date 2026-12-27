"""vm484. Choose one intact vision pair on four observed frames, with all weights frozen."""
import numpy as np
import torch

import boardvision_eval as codec
import cross_data
import cross_discs
import shared_vision
from vision_drift import arguments, digest, PROBES, require, write

SEED = 48401
N = 3144
PAIRS = ("Original","Both3000")
INPUTS = {
    "exp_00222/vision_80000.pt": "f2daeaf6502072e7821cc9bad0bcd6df35c08f587c4a5e7d5bf277eab1ad26ac",
    "exp_00241/Run/960000.pt": "c1634f3bd196a34d5717ea611358c17bd5c6ae3bb44dc6aaa501aafb2a560581",
    "exp_00437/Clean/vision_3000.pt": "c18ca086e68e23501ab4fe89ba78fec6e58131239c6d1effbf78cd55468002fd",
    "exp_00437/samples.npz": "dd2ebedb4b57193473c6c806f2ca61aed1691e8fff4f755d918d49f446cbba93",
    "exp_00483/config.json": "e509cc1708f13e434b1feb7a65108b8274f114008d29f6e253eaa7a73a6bc109",
    "exp_00483/pixels/A_Both3000.npz": "4712c4079d40c549ce4f6d491a6eb5771046b4e78672c85bde5a7a62b0248a3b",
    "exp_00483/pixels/A_Original.npz": "1d3d93a5898913f838c528a8c6fd04b26651fb34a4e7b3a6a629e68e39e2bde9",
    "exp_00483/pixels/Cursor_Both3000.npz": "aee449a4dce99a61b7cd0d300e8e4fba3f60cc65efc8c90d821640e6e29dd492",
    "exp_00483/pixels/Cursor_Original.npz": "bf1c4cfca2d042097f8ba3dbe1862ef2f7315783fbc1dfdd41e1ebdfb124d2e3",
    "exp_00483/pixels/Discs_Both3000.npz": "462780f9a10dce08f37f746191eb586b52a42fec69a1daefc9168bfbad1bdd28",
    "exp_00483/pixels/Discs_Original.npz": "0ab5dd924207d0660e9c4617563e1be38895659bcb08e41fc5f246dc29163d45",
    "exp_00483/pixels/examples.npz": "8f56783d223b26cf654e9e5b588b02ba26d9288017ee242c050b8e299986da33",
    "exp_00483/summary.json": "a865be35162e221c6fa71fe3f4a800ac4a390544985aae5e5980da3c33e955b0",
}


def sources(data):
    for file, sha in INPUTS.items():
        require(digest((data/file).read_bytes()) == sha, "Source mismatch "+file)


def observed(data):
    """Only observed pixels. Concatenation order is undone before comparisons."""
    require(tuple(cross_discs.OPEN) == PROBES and tuple(cross_data.S.OPEN) == PROBES,"Wrong recordings")
    letters = cross_data.exam("A")
    np.testing.assert_array_equal(letters["recordings"],np.repeat(PROBES,32))
    pages = cross_data.render(letters["history"].reshape(-1,24,16)[:,-4:])
    blocks = []
    for seed in PROBES:
        recording,e,t = cross_discs._recording(seed)
        blocks.append(recording.frames[e[:,None],t[:,None]+np.arange(-3,1)])
    with np.load(data/"exp_00437/samples.npz") as f:
        cursor = f["input_0"]
    frames = np.concatenate((pages,*blocks,cursor))
    require(frames.dtype==np.uint8 and frames.shape==(N,4,64,64),"Wrong observed inputs")
    return frames


def choose(clips, first, second):
    require(clips.shape==first.shape==second.shape and clips.shape[1:]==(4,64,64)
            and clips.dtype==first.dtype==second.dtype==np.uint8,"Expected uint8 four-frame clips")
    def error(x):
        return np.abs(x.astype(np.int16)-clips).sum((1,2,3),dtype=np.int64)
    a,b = error(first),error(second)
    return dict(original=a,standard=b,choice=b<a)


@torch.inference_mode()
def route(clips, pairs):
    """No row metadata, prior information or feedback between observations."""
    require(len(pairs)==2 and all(not p.training and not any(t.requires_grad for t in p.parameters())
                                  for p in pairs), "Expected two frozen visual pairs")
    x = torch.from_numpy(clips).cuda()
    repaints = [codec.reconstruct(pair,x) for pair in pairs]
    return choose(clips,*repaints),repaints


def controls(data, frames):
    """Compare the archived visible frames after undoing the permutation."""
    for name,values in zip(PAIRS,frames,strict=True):
        for source,region in (("A",values[:896]),("Discs",values[896:1920]),("Cursor",values[1920:])):
            with np.load(data/"exp_00483/pixels"/f"{source}_{name}.npz") as f:
                expected = f["frames"] if source=="Cursor" else f["still"]
            current = region if source=="Cursor" else region[:,-1]
            np.testing.assert_array_equal(current,expected,strict=True,err_msg=f"{source} {name}")
            print(source,name,len(current),"matched observed controls",flush=True)


@torch.inference_mode()
def check_independence(x,pair,expected):
    """Replace half the other clips with a constant and check every surviving output."""
    if x.shape[0] != N:
        raise ValueError("Mixed row count")
    # Each row survives in exactly one pass, including the short last batch.
    for parity in (0,1):
        trial = np.full_like(x,255*parity)
        trial[parity::2] = x[parity::2]
        painted = codec.reconstruct(pair,torch.from_numpy(trial).cuda())
        np.testing.assert_array_equal(painted[parity::2],expected[parity::2],strict=True)


@torch.inference_mode()
def padded(pair,clips):
    """Emulate the archive's 384-clip encoder with zero dummy clips and 64-clip decoder."""
    frames = []
    for chunk in torch.from_numpy(clips).cuda().split(64):
        raw = torch.zeros((64,24,64,64),device=chunk.device,dtype=chunk.dtype)
        raw[:len(chunk),-4:] = chunk
        z = pair.codes(raw)
        image = pair.paint(z[:,-1:])
        require(torch.isfinite(image).all().item(),"Nonfinite padded probe")
        frames.append((image[:len(chunk)]*255).round().clamp(0,255).byte().cpu().numpy())
    return np.concatenate(frames)


def gap(values,target):
    delta = np.abs(values.astype(np.int16)-target)
    largest = int(delta.max())
    # Additional GPU batch-shape comparison only. The archive byte checks,
    # all decisions and the CPU replay bound are tested independently.
    return dict(differing=int((delta!=0).sum()),pixels=delta.size,max_difference=largest,
                counts=np.bincount(delta.ravel()).tolist(),over_one=(delta>1).sum((0,2,3)).tolist())


@torch.inference_mode()
def audit(data,clips,order,pairs,frames):
    """Only after sealing. No identifying information enters route()."""
    report, native, wide = {}, [], []
    for name,pair,mixed in zip(PAIRS,pairs,frames,strict=True):
        x = clips[order]
        check_independence(x,pair,mixed)
        # Same four observed frames with the archive's 64x6 encoder shape
        # for every clip. Padding is constant. Decisions are already locked.
        expanded = padded(pair,x)
        wide.append(expanded)
        # For a separate control only, match both original archive shapes.
        old_worlds = expanded[np.argsort(order)[:1920]]
        cursor = codec.reconstruct(pair,torch.from_numpy(clips[1920:]).cuda())
        actual = np.concatenate((old_worlds,cursor))
        native.append(actual)
        primary = mixed[np.argsort(order)]
        report[name] = dict(all_wide=gap(mixed,expanded),
            A=gap(primary[:896],actual[:896]),Discs=gap(primary[896:1920],actual[896:1920]),
            Cursor=gap(primary[1920:],actual[1920:]))
    controls(data,native)
    common = choose(clips[order],*frames)
    other = choose(clips[order],*wide)
    reference = choose(clips,*native)
    np.testing.assert_array_equal(common["choice"],other["choice"],strict=True)
    np.testing.assert_array_equal(common["choice"],reference["choice"][order],strict=True)
    print("Perturbation, archive parity and choice checks passed",report,flush=True)
    return report,other,reference


def run(out,data):
    require(not out.exists() or not any(out.iterdir()),"Use a fresh directory")
    torch.use_deterministic_algorithms(True)
    sources(data)
    clips = observed(data)
    order = np.random.default_rng(SEED).permutation(N)
    pairs = [shared_vision.load("cuda",folder=data/"exp_00222"),
             codec.load(data/"exp_00437","Clean",3000,"cuda")]
    result,frames = route(clips[order],pairs)
    result["order"] = order
    ties = int((result["original"]==result["standard"]).sum())
    out.mkdir(parents=True,exist_ok=True)
    # Keep decisions in their original shuffled order. Save before opening reference pixels.
    with (out/"routing.npz").open("xb") as f:
        np.savez(f,**result,ties=np.int64(ties))
    decoded = [x[np.argsort(order)] for x in frames]
    checks,wide,native = audit(data,clips,order,pairs,frames)
    with (out/"parity.npz").open("xb") as f:
        np.savez(f,**{"wide_"+k:v for k,v in wide.items()},**{"native_"+k:v for k,v in native.items()})
    with (out/"observed.npz").open("xb") as f:
        np.savez_compressed(f,clips=clips,original=decoded[0],standard=decoded[1])
    write(out/"config.json",dict(parity=checks,inputs=INPUTS,seed=SEED,probes=PROBES,torch=str(torch.__version__),
          gpu=torch.cuda.get_device_name(),numpy=np.__version__,routing_sha256=digest((out/"routing.npz").read_bytes()),
          observed_sha256=digest((out/"observed.npz").read_bytes())))
    print(N,"sealed decisions,",ties,"ties",flush=True)


if __name__=="__main__":
    run(*arguments())

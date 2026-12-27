"""vm483. Two slower Clean continuations. Fixed vm241 forecasts are read-only."""
import json

import numpy as np
import torch

import boardvision as clean
import boardvision_eval as board
import cross_discs
import folio_train
import shared_vision
import shift_train
import vision_drift as drift
import vision_drift_score as reader
from vision_drift import require

RATES = {"Tenth": .00003, "Hundredth": .000003}
TICKS = (500, 3000)
CONTROLS = {"Original": ("Shared", 0), "Both500": ("Clean", 500), "Both3000": ("Clean", 3000)}
WORLDS = ("A", "Discs")
PER_RECORDING = {"A": 3584, "Discs": 512}
INPUTS = {k:v for k,v in drift.SOURCES.items() if not k.endswith("vision_20000.pt")}
INPUTS.update({
    "exp_00437/training.json": "56b6229fba8b0eed21a84958242f77bc841430561c1e2a2e21916d4f37726dbc",
    "exp_00437/samples.npz": "dd2ebedb4b57193473c6c806f2ca61aed1691e8fff4f755d918d49f446cbba93",
    "exp_00437/schedule.npz": "51c70b421580bbe3c9659b90d76dc045dc1fa9e8f988c51db84a5f00c4a4334d",
    "exp_00437/summary.json": "3283296934cfe1f51854893305ad572db69c45a92e6772b606061b47045b92c4",
    "exp_00437/recon/Shared_0_0.npz": "bf1c4cfca2d042097f8ba3dbe1862ef2f7315783fbc1dfdd41e1ebdfb124d2e3",
    "exp_00437/recon/Clean_500_0.npz": "54021359bdd5d17197702edece1bc526d2858fcb057fdd3ea8676abe83f9c79a",
    "exp_00437/recon/Clean_3000_0.npz": "aee449a4dce99a61b7cd0d300e8e4fba3f60cc65efc8c90d821640e6e29dd492",
    "exp_00482/pixels/A_Original.npz": "1d3d93a5898913f838c528a8c6fd04b26651fb34a4e7b3a6a629e68e39e2bde9",
    "exp_00482/pixels/A_Both500.npz": "676f9c97b21130eb81df4418f87ffd45d092639b3ab3cfdf048056ecfe7fa610",
    "exp_00482/pixels/A_Both3000.npz": "4712c4079d40c549ce4f6d491a6eb5771046b4e78672c85bde5a7a62b0248a3b",
    "exp_00482/pixels/Discs_Original.npz": "0ab5dd924207d0660e9c4617563e1be38895659bcb08e41fc5f246dc29163d45",
    "exp_00482/pixels/Discs_Both500.npz": "66c9e875dcb96b3fb78f41ae0002ae1e8577355dff542d1cad40e04fd3f09fe2",
    "exp_00482/pixels/Discs_Both3000.npz": "462780f9a10dce08f37f746191eb586b52a42fec69a1daefc9168bfbad1bdd28",
    "exp_00482/summary.json": "eb707557acf9cec459a8f882e274a6893273a925e49eecc48065da3dcbbf72c4",
})


def sources(data):
    for file, sha in INPUTS.items():
        require(drift.digest((data/file).read_bytes()) == sha, "Input mismatch "+file)


def compare(file, actual):
    with np.load(file, allow_pickle=False) as saved:
        require(set(saved.files) == set(actual), "Archive keys "+str(file))
        for key, value in actual.items():
            np.testing.assert_array_equal(saved[key], value, strict=True, err_msg=f"{file} {key}")


def setup(data):
    sources(data)
    root = data/"exp_00437"
    plan, test = clean.schedule(), clean.samples()  # Full 20k draw order matters.
    compare(root/"schedule.npz", plan)
    compare(root/"samples.npz", test)
    require(set(map(tuple, plan["pool"])).isdisjoint(map(tuple, test["starts"])), "Test layout in pool")
    np.testing.assert_array_equal(test["target"], test["input_0"], strict=True)
    return plan, test["target"]


def old_scores(path, name):
    result = {}
    for world in WORLDS:
        with np.load(path/f"{world}_{name}.npz") as f:
            frames = f["forecast"]
        if world == "A":
            counts = reader.letters(frames)["hit"].reshape(7,4,32,16).sum((0,2,3))
        else:
            counts = cross_discs.read(np.arange(1024),frames)["food"]["hits"].reshape(4,256).sum(1)
        result[world] = counts.tolist()
    return result


def stop(before, now):
    verdict = {}
    for world, n in PER_RECORDING.items():
        lost = np.array(before[world])-np.array(now[world])
        require(lost.shape == (4,), "Missing open recording")
        verdict[world] = bool(10*lost.sum() >= 3*4*n and (5*lost >= n).all())
    return verdict


@torch.inference_mode()
def render(data, path, obs, cursor, predictor, pair, name):
    require(not pair.training and not any(p.requires_grad for p in pair.parameters()), "Unfrozen pair")
    frames = board.reconstruct(pair, cursor)
    with (path/f"Cursor_{name}.npz").open("xb") as f:
        np.savez_compressed(f,frames=frames)
    if name in CONTROLS:
        arm,tick = CONTROLS[name]
        compare(data/"exp_00437/recon"/f"{arm}_{tick}_0.npz",dict(frames=frames))
    for world, observations in obs.items():
        codes = drift.outputs(pair, predictor, *observations, "cuda")
        drift.render_arm(world, name, codes, pair, path, data/drift.ROOT)
        if name in CONTROLS:
            file = f"{world}_{name}.npz"
            with np.load(path/file, allow_pickle=False) as f:
                compare(data/"exp_00482/pixels"/file, f)
    print(name, "complete", "matched archives" if name in CONTROLS else "", flush=True)


def load_new(data, folder, tick, device):
    pair = shared_vision.load("cpu", folder=data/"exp_00222")
    record = torch.load(folder/f"vision_{tick}.pt", map_location="cpu", weights_only=True)
    weights = record.pop("state")
    require(record == dict(arm=folder.name, tick=tick, source=shared_vision.SHA256, model=pair.cfg),
            "Visual snapshot metadata")
    pair.load_state_dict(weights)
    return pair.eval().requires_grad_(False).to(device)


def run(out,data):
    require(not out.exists() or not any(out.iterdir()), "Use an empty output directory")
    cfg = json.loads((data/"exp_00437/training.json").read_text())
    torch.use_deterministic_algorithms(True)
    expected = dict(source=shared_vision.SHA256, arms=list(clean.ARMS), steps=list(clean.SAVES),
                    batch=clean.BATCH, seed=45201, sigma_seed=45203, torch=str(torch.__version__),
                    cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    require(expected == cfg, "vm437 training environment mismatch")
    require(torch.get_default_dtype() == torch.float32 and torch.get_float32_matmul_precision() == "highest",
            "Unexpected update precision")
    plan, target = setup(data)
    path = out/"pixels"
    path.mkdir(parents=True)
    cursor = torch.from_numpy(target).cuda()
    obs = drift.observations()
    with (path/"examples.npz").open("xb") as f:
        np.savez(f, **{w+"_"+label:frames[drift.examples(w)] for w,items in obs.items()
                        for label,frames in zip(("history","future"),items,strict=True)})
    original, pred = folio_train.initial(data/"exp_00222","cuda")
    weights = shift_train.checkpoint(data/drift.ROOT,960000,"Pixels")["weights"]
    before = weights.clone()
    shift_train.M.bind(weights.cuda(),pred.parameters())
    require(not pred.training and not any(p.requires_grad for p in pred.parameters()),"Predictor is live")
    for name,(arm,tick) in CONTROLS.items():
        pair = board.load(data/"exp_00437",arm,tick,"cuda") if tick else original
        render(data,path,obs,cursor,pred,pair,name)
    base = old_scores(path,"Original")
    print("Reference counts",base,flush=True)
    stream = clean.Stream(plan,"cuda")
    decisions = {}
    for label,lr in RATES.items():
        folder = out/label
        folder.mkdir()
        pair = shared_vision.load("cuda", folder=data/"exp_00222")
        torch.testing.assert_close(original.state_dict(),pair.state_dict(),rtol=0,atol=0)
        learner = clean.Training(pair,True)
        group, = learner.opt.param_groups
        require(group["lr"] == .0003 and group["weight_decay"] == 0 and group["fused"]
                and group["capturable"] and not learner.opt.state, "Wrong optimizer")
        group["lr"] = lr  # Set once, before CUDA capture.
        losses = torch.empty(TICKS[-1], device="cuda")
        for i in range(TICKS[-1]):
            losses[i].copy_(learner.step(*stream.batch(i,"Clean",None)))
            tick = i+1
            if tick not in TICKS:
                continue
            require(torch.isfinite(losses[:tick]).all().item() and group["lr"] == lr, "Unstable run")
            clean.checkpoint(folder,learner,tick,label)
            torch.save(learner.opt.state_dict(),folder/f"optimizer_{tick}.pt")
            # Score a distinct, frozen copy from the checkpoint, leaving the graph intact.
            frozen = load_new(data,folder,tick,"cuda")
            name = f"{label}{tick}"
            render(data,path,obs,cursor,pred,frozen,name)
            if tick == 500:
                counts = old_scores(path,name)
                destructive = stop(base,counts)
                decisions[label] = dict(at500=counts,stop=destructive)
                print(label,decisions[label],flush=True)
                if any(destructive.values()):
                    break
        np.save(folder/"losses.npy",losses[:tick].cpu().numpy(),allow_pickle=False)
        del learner, pair, frozen
    torch.testing.assert_close(shift_train.M.flat(pred.parameters()).detach().cpu(),before,rtol=0,atol=0)
    drift.write(out/"config.json", dict(inputs=INPUTS, reference_environment=expected, probes=drift.PROBES,
                predictor_sha256=drift.digest(before.numpy()),rates=RATES,reference_counts=base,
                decisions=decisions, numpy=np.__version__,precision=torch.get_float32_matmul_precision()))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run(*drift.arguments())

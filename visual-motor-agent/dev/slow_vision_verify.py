"""Second reading of vm483. CPU checks use direct modules, integer shifts and raw board tiles."""
import json

import numpy as np
import torch

import boardvision_verify as boards
import cross_check
import latent_wm
import shared_vision
import shift_check
import vision_drift_verify as old
from slow_vision import sources, INPUTS
from vision_drift import arguments, digest, require


def verify_optimizer(folder, tick, lr, model):
    saved = torch.load(folder/f"optimizer_{tick}.pt", map_location="cpu", weights_only=True)
    opt, = saved["param_groups"]
    require(opt["lr"] == lr and opt["weight_decay"] == 0 and opt["betas"] == (.9,.999)
            and opt["eps"] == 1e-8 and opt["capturable"] and opt["fused"],"AdamW settings")
    require(len(set(opt["params"])) == len(opt["params"]) == len(saved["state"]), "Optimizer coverage")
    for key,p in zip(opt["params"],model.parameters(),strict=True):
        values = saved["state"][key]
        require(values["step"].item() == tick, "Optimizer age")
        for field in ("exp_avg","exp_avg_sq"):
            x = values[field]
            require(x.shape == p.shape and x.dtype == p.dtype and torch.isfinite(x).all().item(),"Moment shape")
        require(values["exp_avg_sq"].min() >= 0,"Negative second moment")


@torch.inference_mode()
def inspect_pair(pair,pred,archive,history,future,world):
    start = np.arange(4)*(32 if world == "A" else 256)
    selected = np.r_[start,start+(6*128+31 if world == "A" else 255)]
    end = 6 if world=="A" else 7

    def encode(frames):
        clips = torch.from_numpy(frames[selected]).float().reshape(-1,4,64,64)/255
        return pair.eye(clips).reshape(len(selected),-1,64,4,4)

    past = encode(history)
    z = past[:,5:6] + pred.ahead_block(past)
    worst = 0
    for kind,code in zip(old.SOURCES,(z,encode(future),past[:,5:6]),strict=True):
        x = pair.hand(code.flatten(0,1)).reshape(len(selected),-1,64,64)
        direct = (255*x).round().clamp(0,255).short().numpy()
        frame = -1 if kind=="still" else end
        expected = archive[kind]
        require(expected.shape == (len(history),64,64) and expected.dtype == np.uint8,"Endpoint shape")
        worst = max(worst,int(np.abs(direct[:,frame]-expected[selected]).max()))
        if kind != "still":
            sample = archive[kind+"_samples"]
            np.testing.assert_array_equal(sample[:,end],expected[start])
            worst = max(worst,int(np.abs(direct[:4]-sample).max()))
    require(worst <= 1,"CPU forecast rounding")
    return worst


def inputs():
    grids = cross_check.letters("A")[:2]
    pages = tuple(shift_check.pixels(x.reshape(-1,n,16)) for x,n in zip(grids,(24,8),strict=True))
    histories, futures, objects = [], [], []
    for seed,exam in zip(old.SEEDS,cross_check.recordings(),strict=True):
        require(seed == exam.seed,"Recording")
        e,t = exam.regular()
        histories.append(exam.frames[e[:,None],t[:,None]+np.arange(-23,1)])
        futures.append(exam.frames[e[:,None],t[:,None]+np.arange(1,9)])
        objects.append(exam.things(e,t+8))
    return {"A":(*pages,old.letters),
            "Discs":(np.vstack(histories),np.vstack(futures),lambda x:old.motion(x,objects))}


def assessment(row,base,normal):
    lost = {w:base[w]["forecast"]["hits"]-row[w]["forecast"]["hits"] for w in ("A","Discs")}
    # Integer thresholds for 14,336 and 2,048 targets, respectively.
    retained = lost["A"] <= 1433 and lost["Discs"] <= 204
    exact = row["cursor"]["exact_clips"] >= 1163
    ratio = {}
    acquired = exact
    for key in ("edge_mae","object_mae"):
        first, now, ref = [r["cursor"][key] for r in (base,row,normal)]
        ratio[key] = (first-now)/(first-ref)
        if now > (first+3*ref)/4:
            acquired = False
    require(row["assessment"] == dict(lost=lost,retained=retained,improvement_fraction=ratio,exact=exact,
                                       acquired=acquired,passed=acquired and retained), "Gate mismatch")


def verify(out,data):
    sources(data)
    cfg = json.loads((out/"config.json").read_text())
    summary = json.loads((out/"summary.json").read_text())
    rows = summary["arms"]
    rates = dict(Tenth=3e-5,Hundredth=3e-6)
    require(cfg["rates"] == rates and cfg["inputs"] == INPUTS and cfg["probes"] == old.SEEDS,"Input record")
    require(cfg["precision"] == "highest" and cfg["reference_environment"] ==
            json.loads((data/"exp_00437/training.json").read_text()),"Precision or environment")
    require(cfg["decisions"] == summary["decisions"],"Different stop records")
    roots = {"Original":("Shared",0),"Both500":("Clean",500),"Both3000":("Clean",3000)}
    base = rows["Original"]
    ref = {w:base[w]["forecast"]["by_recording"] for w in ("A","Discs")}
    require(cfg["reference_counts"] == ref,"Reference counts")
    for name,rate in rates.items():
        counts = {w:rows[name+"500"][w]["forecast"]["by_recording"] for w in ref}
        lost = {w:np.subtract(ref[w],counts[w]) for w in ref}
        stop = dict(A=lost["A"].sum()>=4301 and lost["A"].min()>=717,
                    Discs=lost["Discs"].sum()>=615 and lost["Discs"].min()>=103)
        require(summary["decisions"][name] == dict(at500=counts,stop=stop), "Wrong early stop")
        ticks = [500] if any(stop.values()) else [500,3000]
        loss = np.load(out/name/"losses.npy",allow_pickle=False)
        require(loss.shape == (ticks[-1],) and np.isfinite(loss).all() and (loss>=0).all(),"Loss count")
        require({p.name for p in (out/name).glob("*.pt")} ==
                {f"{key}_{t}.pt" for t in ticks for key in ("vision","optimizer")},"Unplanned snapshots")
        for tick in ticks:
            roots[name+str(tick)] = (name,tick)
    require(set(rows) == set(roots),"Wrong set of reported snapshots")
    cursor = boards.samples(data/"exp_00437")
    boards.schedule(data/"exp_00437",cursor["starts"])
    state = torch.load(data/"exp_00241/Run/960000.pt",map_location="cpu",weights_only=True)
    require(cfg["predictor_sha256"] == digest(state["weights"].numpy()), "Wrong frozen predictor")
    model = shared_vision.load("cpu",folder=data/"exp_00222")
    pred = latent_wm.Model(model.cfg).predictor.eval()
    torch.nn.utils.vector_to_parameters(state["weights"],pred.parameters())
    probes = inputs()
    path = out/"pixels"
    with np.load(path/"examples.npz") as f:
        for w,(h,u,_) in probes.items():
            idx = np.arange(4)*(32 if w == "A" else 256)
            np.testing.assert_array_equal(f[w+"_history"],h[idx])
            np.testing.assert_array_equal(f[w+"_future"],u[idx])
    original = {}
    with np.load(out/"outcomes.npz") as evidence:
        for name,(arm,tick) in roots.items():
            row = rows[name]
            require((row["arm"],row["step"]) == (arm,tick),"Arm or step")
            if tick:
                folder = data/"exp_00437/Clean" if arm == "Clean" else out/arm
                boards.weights(folder,arm,tick,model)
                if arm in rates:
                    verify_optimizer(folder,tick,rates[arm],model)
                assessment(row,base,rows["Both"+str(tick)])
            with np.load(path/f"Cursor_{name}.npz") as f:
                frames = f["frames"]
            if arm not in rates:
                with np.load(data/"exp_00437/recon"/f"{arm}_{tick}_0.npz") as f:
                    np.testing.assert_array_equal(f["frames"],frames,strict=True)
            boards.check_scores(frames,cursor,row["cursor"])
            _,gap,_ = boards.replay(model,cursor[0],frames)
            print(name,"boards, groups, commands checked. Max CPU gap",gap,flush=True)
            for world,(history,future,read) in probes.items():
                file = f"{world}_{name}.npz"
                with np.load(path/file) as f:
                    if arm not in rates:
                        with np.load(data/"exp_00482/pixels"/file) as archival:
                            for key in archival.files:
                                np.testing.assert_array_equal(archival[key],f[key],strict=True)
                    gap = inspect_pair(model,pred,f,history,future,world)
                    for kind in old.SOURCES:
                        counts = read(f[kind])
                        if not tick:
                            original[(world,kind)] = counts["hit"]
                        for key,arr in counts.items():
                            np.testing.assert_array_equal(arr,evidence[f"{world}_{name}_{kind}_{key}"],strict=True)
                        require(row[world][kind] == old.metrics(counts,original[(world,kind)]),"Forecast totals")
                    print(name,world,"recounted. Max CPU gap",gap,flush=True)
    print(len(rows),"matched points. Verified all assessment and stop decisions.")


if __name__ == "__main__":
    verify(*arguments())

"""Task 00302. Audit compact optimizer state and both predictor views."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

import assignment_check as audit
import cross_data as data
import cross_check as cross
import folio_check
from shift_check import pixels
from folio_eval import archive
from folio_train import initial
import joint_scores
from priming_audit import require
from shift_train import M, checkpoint
from trace_train import original
import vectors_train as tr


def expected(arm,net):
    if arm=="Full":
        return np.arange(2699200,dtype=np.int64)
    if arm=="Random":
        idx = np.random.default_rng(302).choice(2699200,15808,replace=False)
        return np.sort(idx)
    require(arm=="Vectors","Unknown mask")
    parts = []
    i = 0
    for name,p in net.named_parameters():
        if name=="blank" or name.endswith(".bias") or name.endswith(("n1.weight","n2.weight","norm.weight")):
            parts.append(np.arange(i,i+p.numel()))
        i += p.numel()
    vec = np.concatenate(parts)
    require(i==2699200 and len(vec)==15808,"Incorrect structure")
    return vec


def parity(vision,discs,arms=tr.ARMS,lr=.00003):
    """Do ordinary per-tensor AdamW then restore the shared values after every step."""
    base,_ = original(discs,960000)
    x = torch.from_numpy(data.frames("D",0,None)).cuda()
    for arm in arms:
        codec,net = initial(vision,"cuda")
        control = copy.deepcopy(net).requires_grad_(True)
        M.bind(base["weights"].cuda(),control.parameters())
        trial = tr.Trainer(codec,net,base,arm,lr=lr)
        ids = torch.from_numpy(expected(arm,control)).cuda()
        require(torch.equal(ids,trial.ids),"Wrong edited parameters")
        opt = torch.optim.AdamW(control.parameters(),lr=lr,weight_decay=0.,fused=True,capturable=True)
        offset = 0
        for p in control.parameters():
            end = offset+p.numel()
            a,b = base["moments"][:,offset:end].cuda()
            opt.state[p] = dict(step=torch.tensor(900480.,device="cuda"),
                                exp_avg=a.view_as(p).contiguous(),exp_avg_sq=b.view_as(p).contiguous())
            offset = end
        original_weights = base["weights"].cuda()
        mask = torch.zeros_like(original_weights,dtype=torch.bool)
        mask[ids] = True
        for i in range(16):
            b = x[None,i:i+32]
            got = trial.step(b)
            z = codec.codes(b[:,:24])
            y = z[:,-1:]+control.ahead_block(z)
            code = (y-codec.codes(b[:,24:])).square().mean()
            pixel = (codec.paint(y)-b[:,24:].float()/255).square().mean()
            torch.testing.assert_close(got,torch.stack((code,pixel)).detach(),rtol=0,atol=0)
            (code+pixel).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                restored = torch.where(mask,M.flat(control.parameters()),original_weights)
                M.bind(restored,control.parameters())
                require(torch.equal(trial.live,restored),"Private update differs from full AdamW")
                for j,key in enumerate(("exp_avg","exp_avg_sq")):
                    m = M.flat(opt.state[p][key] for p in control.parameters())
                    require(torch.equal(m[ids],trial.moments[j]),"Private moment error")
            require(trial.clock.item()==900481+i,"Clock mismatch")
        print(arm,"matched 16 independent updates",flush=True)


@torch.inference_mode()
def probe_inputs(model):
    """Independently render eight boards per age and 16 cases per motion recording."""
    boards = np.array([0,17,32,49,64,81,96,113])
    ids = (128*np.arange(7)[:,None]+boards).ravel()
    cases = {}
    for world in ("A","D"):
        observed = cross.letters(world)[0].reshape(-1,24,16)
        cases[world] = ids,pixels(observed[ids])
    blocks = []
    local = np.arange(0,256,17)
    for recording in cross.recordings():
        episode,tick = recording.regular()
        rows = tick[local,None]+np.arange(-23,1)
        blocks.append(recording.frames[episode[local,None],rows])
    cases["Discs"] = (256*np.arange(4)[:,None]+local).ravel(),np.concatenate(blocks)
    encoded = {}
    for world,(ids,images) in cases.items():
        x = torch.from_numpy(images)
        require(x.shape == (len(ids),24,64,64), "Unexpected observation window")
        encoded[world] = (ids,model.codes(x[:,:16]),model.codes(x[:,16:]),
                          x[:,16:].double()/255,model.codes(x))
    return encoded


@torch.inference_mode()
def predict_cpu(model,inputs,weights):
    """The short predictor gets only frames 1..16. Forecast separately from all 24."""
    torch.nn.utils.vector_to_parameters(weights,model.predictor.parameters())
    predictions = {}
    for world,(ids,prefix,target,observed,whole) in inputs.items():
        check = prefix[:,3:4]+model.predictor.ahead_block(prefix)
        latent = (check-target).double().square().flatten(1).mean(1)
        image = (model.paint(check).double()-observed).square().flatten(1).mean(1)
        codes = whole[:,5:6]+model.predictor.ahead_block(whole)
        future = model.paint(codes)
        require(torch.isfinite(future).all(), "Invalid CPU forecast")
        rendered = (future*255).round().clamp(0,255).byte().numpy()
        predictions[world] = ids,np.column_stack((latent,image)),rendered
    return predictions


def check_candidates(saved,predictions,label):
    """Compare both evidence terms, scored images and all eight displayed sample frames."""
    maxima = np.zeros(3)
    for world,(ids,loss,frames) in predictions.items():
        evidence = saved[world+"_loss"]
        images = saved[world+"_pixels"]
        examples = saved[world+"_sample"]
        horizon = 7 if world=="Discs" else 6
        sample = [0] if world=="Discs" else [0,384]
        at = np.searchsorted(ids,sample)
        np.testing.assert_array_equal(ids[at],sample)
        require(images.dtype==examples.dtype==np.uint8 and evidence.dtype==np.float32,
                "Bad forecast archive types")
        for j in range(len(loss)):
            reference = evidence[j,ids]
            context = f"{label} {world} view {j}"
            np.testing.assert_allclose(loss[j],reference,atol=.0001,rtol=.0001,err_msg=context)
            maxima[:2] = np.maximum(maxima[:2],np.abs(loss[j]-reference).max(0))
            for cpu,gpu in ((frames[j,:,horizon],images[j,ids]),(frames[j,at],examples[j])):
                require(cpu.shape==gpu.shape, f"{context} image shape")
                rmse = np.sqrt(np.square(cpu.astype(np.float32)-gpu).mean((-2,-1))).max()
                require(rmse<1, f"{context} maximum per-frame RMSE {rmse} on byte scale")
                maxima[2] = max(maxima[2],rmse)
    print(label, "CPU max latent/pixel loss errors and frame RMSE", *maxima, flush=True)
    return maxima


def spot_check(model,inputs,first,base,ids,values,path):
    # Rebuild independently from the parent and the audited mask, without vectors_eval.
    second = base.index_copy(0,torch.from_numpy(ids),torch.from_numpy(values))
    alternative = predict_cpu(model,inputs,second)
    both = {world:(indices,np.stack([loss,alternative[world][1]]),
                   np.stack([frames,alternative[world][2]]))
            for world,(indices,loss,frames) in first.items()}
    with np.load(path,allow_pickle=False) as f:
        return check_candidates(f,both,f"{path.parent.name}/{path.stem}")


def validate(out,source,vision,discs):
    base,_ = original(discs,960000)
    model = folio_check.initial(vision)
    net = model.predictor
    inputs = probe_inputs(model)
    first = predict_cpu(model,inputs,base["weights"])
    parent = source/"Standard"
    with np.load(parent/"training.npz") as f:
        hashes,losses = f["sha256"],f["losses"]
    summary = {}
    for name in tr.ARMS:
        folder = out/name
        ids = expected(name,net)
        with np.load(folder/"training.npz") as f:
            np.testing.assert_array_equal(f["sha256"],hashes,strict=True)
            trace = f["losses"]
            require(trace.shape==(192,469,2) and np.isfinite(trace).all(),"Bad training trace")
            if name=="Full":
                np.testing.assert_array_equal(trace.reshape(-1,2),losses,strict=True)
        results = {}
        for t in tr.SAVES:
            with np.load(folder/f"{t}.npz") as f:
                np.testing.assert_array_equal(f["indices"],ids,strict=True)
                w,m = f["values"],f["moments"]
                require(w.shape==ids.shape and m.shape==(2,len(w)) and np.isfinite(w).all()
                        and np.isfinite(m).all() and (m[1]>=0).all(),"Invalid private state")
                require(f["step"]==900480+469*(t//500),"Clock error")
                if t==0 or (name=="Full" and t!=6000):
                    ref = base if t==0 else checkpoint(parent,t,"Pixels")
                    np.testing.assert_array_equal(w,ref["weights"].numpy()[ids],strict=True)
                    np.testing.assert_array_equal(m,ref["moments"].numpy()[:,ids],strict=True)
            rows = json.loads((folder/f"test_{t}.json").read_text())
            path = folder/f"test_{t}.npz"
            probe = t in (0,24000,48000,96000)
            if probe:
                spot_check(model,inputs,first,base["weights"],ids,w,path)
            audit.verify_reading(path,2,rows,probe)
            results[str(t)] = dict(auto=rows["Auto"]["pct"],choices=rows["Auto"]["choice"],
                                   forced=rows["Second"]["pct"],passed=joint_scores.passes(rows["Auto"]))
            if t==0:
                require(all(counts[1]==0 for counts in rows["Auto"]["choice"].values()),"Bad tie")
            require(rows["First"]["pct"]==results["0"]["auto"],"Original score changed")
        summary[name] = dict(private=len(ids),rows=results)
        print(name,results["96000"],flush=True)
    full = summary["Full"]["rows"]["96000"]["auto"]["joint"]
    for small,other in (("Vectors","Random"),("Random","Vectors")):
        r = summary[small]["rows"]
        end = r["96000"]["auto"]["joint"]
        ok = all(r[k]["passed"] for k in ("24000","48000","96000")) and end>=full-10
        lead = end-summary[other]["rows"]["96000"]["auto"]["joint"]
        summary[small].update(advance=ok,lead=lead,prefer=ok and lead>=10)
    archive(out/"summary.json",dict(arms=summary),False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("vision","discs"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--parity",action="store_true")
    args = p.parse_args()
    if args.parity:
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            parity(args.vision,args.discs)
    else:
        validate(args.out,args.source,args.vision,args.discs)

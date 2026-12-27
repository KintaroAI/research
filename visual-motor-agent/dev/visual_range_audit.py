"""vm485. Independent integer transform, all-clip CPU readback and fixed raw probe audit."""
import json

import numpy as np
import torch

import boardvision_verify as board
import latent_wm
import shared_vision
import slow_vision_verify as old
from vision_drift import digest, require
from visual_range import INPUTS, sources

A = np.arange(4)*32
D = 896+np.arange(4)*256
BOARDS = np.array([0,179,180,539,540,611,612,791,792,1151,1152,1223])
DISPLAY = np.r_[A,D,1920+np.array([792,1152,180,612])]


def oracle(clips):
    """Construct a separate raw-byte→transformed-byte table, then index by raw intensity."""
    lut = {}
    out = np.empty_like(clips)
    for i,x in enumerate(clips):
        low,high = int(x.min()),int(x.max())
        if high==low:
            out[i].fill(127)
            continue
        if (low,high) not in lut:
            def rounded(v):
                q,r = divmod((v-low)*255,high-low)
                return q+int(2*r>=high-low)
            values = np.zeros(256,np.uint8)
            values[low:high+1] = [rounded(v) for v in range(low,high+1)]
            lut[low,high] = values
        out[i] = lut[low,high][x]
        require(out[i].min()==0 and out[i].max()==255,"Missing endpoints")
    return out


def control(out,data):
    sources(data)
    cfg = json.loads((out/"config.json").read_text())
    require(cfg["inputs"]==INPUTS and cfg["seed"]==48401 and cfg["probes"]==[1001,3001,3002,3003],"Settings")
    for name in ("routing","observed"):
        require(cfg[name+"_sha256"]==digest((out/f"{name}.npz").read_bytes()),"Changed "+name)


def errors(x,y):
    return np.abs(y.astype(np.int32)-x).reshape(len(x),-1).sum(1)


def locked(out,raw):
    order = np.random.default_rng(48401).permutation(3144)
    with np.load(out/"observed.npz") as f:
        x = f["clips"]
        np.testing.assert_array_equal(oracle(raw),x,strict=True)
        gpu = [f["original"],f["standard"]]
    costs = [errors(x,y) for y in gpu]
    selected = costs[0]>costs[1]
    ties = costs[0]==costs[1]
    with np.load(out/"routing.npz") as f:
        np.testing.assert_array_equal(f["order"],order,strict=True)
        np.testing.assert_array_equal(f["original"],costs[0][order],strict=True)
        np.testing.assert_array_equal(f["standard"],costs[1][order],strict=True)
        np.testing.assert_array_equal(f["choice"],selected[order],strict=True)
        require(f["ties"].item()==int(ties.sum()),"Wrong tie count")
    return x,gpu,costs,selected,ties


def precision(delta,cost_gap,used,shown,*,diagnostic=False):
    """Array aggregate and per-sample tolerances, measured before applying task labels."""
    def hist(block):
        h = np.bincount(block.ravel(),minlength=4)
        return dict(counts=h.tolist(),n=block.size,above_one=int(h[2:].sum()),maximum=int(block.max(initial=0)))
    all_rows = hist(delta)
    tests = dict(pixel_maximum=all_rows["maximum"]<=3,
                 pixel_fraction=10000*all_rows["above_one"]<=delta.size,
                 per_clip_score=bool(20*cost_gap.max()<=16384))
    valid = all(tests.values())
    if not diagnostic:
        require(valid,"Transformed precision failure "+str(tests))
    return dict(all=all_rows,selected=hist(delta[used]),rejected=hist(delta[~used]),displayed=hist(delta[shown]),
                peak_score_gap=float(cost_gap.max()/16384),criteria=tests,passed=valid)


@torch.inference_mode()
def audit(out,data):
    control(out,data)
    with np.load(data/"exp_00484/observed.npz") as f:
        raw = f["clips"]
        cursor = [f[k][1920:] for k in ("original","standard")]
    x,gpu,costs,selected,ties = locked(out,raw)
    print("All rescaled pixels, decisions and costs reproduced.",flush=True)
    pair = shared_vision.load("cpu",folder=data/"exp_00222")
    pred = latent_wm.Model(pair.cfg).predictor.eval()
    weights = torch.load(data/"exp_00241/Run/960000.pt",map_location="cpu",weights_only=True)["weights"]
    torch.nn.utils.vector_to_parameters(weights,pred.parameters())
    board_inputs = board.samples(data/"exp_00437")
    inputs = old.inputs()
    np.testing.assert_array_equal(raw,np.concatenate([inputs[w][0][:,-4:] for w in ("A","Discs")]+[board_inputs[0]]),strict=True)
    cpu,checks = [],{}
    for i,name in enumerate(("Original","Both3000")):
        if i:
            board.weights(data/"exp_00437/Clean","Clean",3000,pair)
        outputs = []
        for batch in torch.from_numpy(x).split(48):
            z = pair.eye(batch.float()/255)
            pixels = (pair.hand(z)*255).round().clamp(0,255).byte().numpy()
            outputs.append(pixels)
        y = np.concatenate(outputs)
        cpu.append(errors(x,y))
        diff = np.abs(y.astype(np.int16)-gpu[i])
        details = checks[name] = precision(diff,np.abs(cpu[i]-costs[i]),selected==bool(i),DISPLAY,diagnostic=True)
        details["by_source"] = {w:dict(peak=int(part.max()),above_one=int((part>1).sum()),
                                  clips_above_three=int((part>3).any(axis=(1,2,3)).sum()))
                       for w,part in zip(("A","Discs","Cursor"),np.split(diff,[896,1920]),strict=True)}
        print(name,"transformed CPU precision",details,flush=True)
        # Unchanged raw downstream checks, 8 histories per old world and 12 cursor cases.
        examples = board_inputs[0][BOARDS]
        raw_board = pair.hand(pair.eye(torch.from_numpy(examples).float()/255))
        raw_diff = np.abs((raw_board*255).round().clamp(0,255).short().numpy()-cursor[i][BOARDS])
        require(raw_diff.max()<=1,"Raw cursor tolerance")
        details["raw"] = dict(Cursor=int(raw_diff.max()))
        for world,(history,future,_) in inputs.items():
            with np.load(data/"exp_00483/pixels"/f"{world}_{name}.npz") as f:
                details["raw"][world] = old.inspect_pair(pair,pred,f,history,future,world)
        print(name,"raw CPU selected probes and all displayed cases",details["raw"],flush=True)
    np.testing.assert_array_equal(cpu[0]>cpu[1],selected,strict=True)
    np.testing.assert_array_equal(cpu[0]==cpu[1],ties,strict=True)
    print("3144 choices and all ties match the independent CPU replay.",flush=True)
    valid = all(pair["passed"] for pair in checks.values())
    if not valid:
        print("FAILED transformed precision. All choices agree. Downstream scores are diagnostic only.",flush=True)
    return dict(candidates=checks,passed=valid,choices_matched=len(selected),ties_matched=len(ties))

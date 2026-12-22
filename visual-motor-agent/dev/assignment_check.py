"""Tasks 00295–296, 00300. Rebuild the streams, replay visit openings, and audit test choices."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import assignment_train as train
import cross_check as C
import cross_discs
from folio_eval import archive
from folio_train import initial
import joint_scores
from priming_audit import require
from priming_scores import _read
from shift_train import checkpoint, M
from trace_train import original

ENDS = (96000,336000,576000,816000)
OPENINGS = (0,*ENDS[:-1])
NAMES = ("First","Second","Third")


def grid(rule,i):
    return np.random.default_rng([241 if rule=="A" else 255,1,i]).permutation(16).astype(np.uint8)


def stream(tape,saves=train.SAVES):
    """Use separate implementations of the cycles, board equivalence and renderer."""
    tape = np.load(tape,mmap_mode="r",allow_pickle=False)
    require(hashlib.sha256(tape).hexdigest()==train.TAPE_DIGEST,"Wrong Discs stream")
    seen = {C.identity(b) for b in C.C.grids()}
    seen.update(C.identity(grid("A",i)) for i in range(0,1920,2))
    require(len(seen)==1088,"Repeated prior or test board")
    hashes,replay = [],{}
    for rule,start,end in (("D",0,192),("Discs",960,1440),("A",1920,2400),("D",192,672)):
        for j in range(start,end):
            if rule=="Discs":
                x = tape[j*500:(j+1)*500]
            else:
                board = grid(rule,j)
                key = C.identity(board)
                require(key not in seen,"Overlapping letter orbits")
                seen.add(key)
                x = C.C.pixels(C.pages(rule,board))[(np.arange(500)//7)%16]
            t = 500*len(hashes)
            if t in saves:
                replay[t] = x.copy()
            hashes.append(np.frombuffer(hashlib.sha256(x).digest(),np.uint8))
    return np.stack(hashes),replay


def decisions(name,scores):
    require(np.isfinite(scores).all() and (scores>=0).all(),"Invalid selection costs")
    if name in ("Random","RandomThree"):
        n,seed = (2,295) if name=="Random" else (3,296)
        rng = np.random.default_rng(seed)
        return np.array([rng.integers(n) for _ in scores],np.uint8)
    best = (scores[:,:,0]+scores[:,:,1]).argmin(1).astype(np.uint8)
    if name in ("Ten","Quarter","Half"):
        retain = dict(Ten=90,Quarter=75,Half=50)[name]
        values = scores.sum(-1).astype(float)
        for i in range(1,len(best)):
            if values[i,best[i]]*100>=values[i,best[i-1]]*retain:
                best[i] = best[i-1]
    return best


def trace(folder,n,hashes):
    with np.load(folder/"training.npz") as f:
        np.testing.assert_array_equal(f["sha256"],hashes,strict=True)
        losses,scores,chosen = f["losses"],f["scores"],f["chosen"]
    require(losses.shape==(1632,469,2) and np.isfinite(losses).all()
            and (losses>=0).all() and losses.dtype==np.float32,"Invalid update costs")
    require(scores.shape==(1632,n,2) and scores.dtype==np.float32,"Invalid evidence table")
    np.testing.assert_array_equal(chosen,decisions(folder.name,scores),strict=True)
    return chosen,scores,losses


@torch.no_grad()
def evidence(codec,net,weights,x):
    """Use four observed clips, checking the loss terms separately from policy code."""
    # Match the gradient flags of the training slots even under no_grad.
    # Frozen slots can use a numerically different attention kernel.
    net.requires_grad_(True)
    frames = torch.from_numpy(x[None,:24]).cuda()
    z = codec.codes(frames[:,:16])
    target = codec.codes(frames[:,16:])
    rows = []
    for w in weights:
        M.bind(torch.from_numpy(w).cuda(),net.parameters())
        y = z[:,3:]+net.ahead_block(z)
        p = codec.paint(y)
        rows.append(torch.stack(((y-target).square().mean((1,2,3,4))[0],
                                 (p-frames[:,16:].float()/255).square().mean((1,2,3))[0])))
    return torch.stack(rows).cpu().numpy()


def replay(codec,net,x,w,m,step,reference):
    """An ordinary AdamW per-parameter optimizer without a flat bank or graph capture."""
    M.bind(torch.from_numpy(w).cuda(),net.parameters())
    net.requires_grad_(True)
    opt = torch.optim.AdamW(net.parameters(),lr=3.e-5,weight_decay=0.,fused=True,capturable=True)
    offset = 0
    for p in net.parameters():
        last = offset+p.numel()
        a,b = torch.from_numpy(m[:,offset:last].copy()).cuda()
        opt.state[p] = dict(step=torch.tensor(float(step),device="cuda"),
                            exp_avg=a.view_as(p),exp_avg_sq=b.view_as(p))
        offset = last
    frames = torch.from_numpy(x[None]).cuda()
    costs = []
    for j in range(469):
        batch = frames[:,j:j+32]
        z = codec.codes(batch[:,:24])
        y = z[:,-1:]+net.ahead_block(z)
        target = batch[:,24:]
        code = torch.nn.functional.mse_loss(y,codec.codes(target))
        image = torch.nn.functional.mse_loss(codec.paint(y),target.float()/255.)
        costs.append(torch.stack((code.detach(),image.detach())))
        (code+image).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    np.testing.assert_array_equal(torch.stack(costs).cpu().numpy(),reference,strict=True)
    net.requires_grad_(False)
    return M.flat(net.parameters()).cpu().numpy()


def states(folder,n,discs,codec,net,episodes,trace,saves=train.SAVES,verify_evidence=True):
    chosen,scores,losses = trace
    state,_ = original(discs,960000)
    prior = state["updates"]
    prev = expected = None
    for t in saves:
        i = t//500
        with np.load(folder/f"{t}.npz") as f:
            w,steps = f["weights"],f["steps"]
            require(w.shape==(n,2699200) and np.isfinite(w).all() and w.dtype==np.float32,"Weights")
            counts = np.bincount(chosen[:i],minlength=n)
            np.testing.assert_array_equal(steps,prior+469*counts,strict=True)
            if t in (*OPENINGS,ENDS[-1]):
                m = f["moments"]
                require(m.shape==(n,2,w.shape[1]) and np.isfinite(m).all() and (m[:,1]>=0).all(),"Moments")
                if t==0:
                    for j in range(n):
                        np.testing.assert_array_equal(w[j],state["weights"].numpy(),strict=True)
                        np.testing.assert_array_equal(m[j],state["moments"].numpy(),strict=True)
        if prev is not None:
            unchanged = counts==prev[1]
            np.testing.assert_array_equal(w[unchanged],prev[0][unchanged],strict=True)
        if expected is not None:
            np.testing.assert_array_equal(w,expected,strict=True)
            expected = None
        if t in episodes:
            x = episodes[t]
            if verify_evidence:
                np.testing.assert_array_equal(evidence(codec,net,w,x),scores[i],strict=True)
            if t in OPENINGS:
                j = chosen[i]
                expected = w.copy()
                expected[j] = replay(codec,net,x,w[j],m[j],steps[j],losses[i])
        prev = w,counts
    print(folder.name,"checked all clocks and 4 complete opening episodes")
    if verify_evidence:
        print(folder.name,"checked",len(episodes),"decisions from pixels")


def standard(folder,source,losses):
    ref = source/"Standard"
    with np.load(ref/"training.npz") as f:
        np.testing.assert_array_equal(f["losses"],losses[:192].reshape(-1,2),strict=True)
    for t in (0,500,3000,12000,24000,48000,96000):
        parent = checkpoint(ref,t,"Pixels")
        with np.load(folder/f"{t}.npz") as f:
            np.testing.assert_array_equal(f["weights"][0],parent["weights"].numpy(),strict=True)
            require(f["steps"][0]==parent["updates"],"Parent clock")
            if t in (0,96000):
                np.testing.assert_array_equal(f["moments"][0],parent["moments"].numpy(),strict=True)
    print("Matched Standard losses, all common weights and clocks, and initial and final moments")


def verify_reading(path,n,rows,recount):
    selected = {}
    with np.load(path) as f:
        for key,size in (("A",896),("D",896),("Discs",1024)):
            costs = f[key+"_loss"]
            require(costs.shape==(n,size,2) and np.isfinite(costs).all(),"Test evidence")
            ids = (costs[:,:,0]+costs[:,:,1]).argmin(0)
            np.testing.assert_array_equal(ids,f[key+"_choice"])
            require(np.bincount(ids,minlength=n).tolist()==rows["Auto"]["choice"][key],"Usage")
            best = max(range(n),key=lambda j:rows[NAMES[j]]["pct"][key])
            require(rows["Informed"]["choice"][key][best]==size,"Wrong diagnostic")
            if recount:
                selected[key] = f[key+"_pixels"][ids,np.arange(size)]
    if recount:
        truth = {k:C.C.IDS[C.letters(k)[1][:,:,6]].reshape(-1,16) for k in ("A","D")}
        correct = {k:_read(selected[k])==truth[k] for k in truth}
        row = rows["Auto"]
        for k in truth:
            require(correct[k].sum()==row[k]["correct"],"Letter score")
        both = (correct["A"] & correct["D"] & (truth["A"]!=truth["D"])).sum()
        require(both==row["pairs"]["disagree"]["both"],"Joint score")
        counts = cross_discs.read(np.arange(1024),selected["Discs"])
        for k,vals in counts.items():
            require(vals["hits"].sum()==row["Discs"][k]["hits"],"Motion score")


def readings(folder,n,chosen):
    results = {}
    for t in train.SAVES:
        rows = json.loads((folder/f"test_{t}.json").read_text())
        verify_reading(folder/f"test_{t}.npz",n,rows,t in (*OPENINGS,ENDS[-1]))
        results[str(t)] = dict(auto=rows["Auto"]["pct"],passed=joint_scores.passes(rows["Auto"]),
                               choices=rows["Auto"]["choice"],informed=rows["Informed"]["pct"],
                               forced=[rows[name]["pct"] for name in NAMES[:n]])
    visits = []
    for a,b in zip(OPENINGS,ENDS):
        ids = chosen[a//500:b//500]
        visits.append(dict(start=a,end=b,episodes=np.bincount(ids,minlength=n).tolist(),
                           switches=int((ids[1:]!=ids[:-1]).sum())))
    joint = [results[str(t)]["auto"]["joint"] for t in ENDS]
    first = next((t for t in train.SAVES if results[str(t)]["passed"]),None)
    return dict(visits=visits,rows=results,mean_joint=sum(joint)/4,first_pass=first,
                all_ends=all(results[str(t)]["passed"] for t in ENDS))


def capacity_result(out,summary):
    with np.load(out/"Error"/"training.npz") as two, np.load(out/"Three"/"training.npz") as three:
        different = np.flatnonzero(two["chosen"]!=three["chosen"])
        stop = int(different[0]) if len(different) else len(two["chosen"])
        np.testing.assert_array_equal(two["scores"][:stop],three["scores"][:stop,:2],strict=True)
        np.testing.assert_array_equal(two["losses"][:stop],three["losses"][:stop],strict=True)
        for t in train.SAVES:
            if t>stop*500:
                break
            with np.load(out/"Error"/f"{t}.npz") as ref,np.load(out/"Three"/f"{t}.npz") as extra:
                for key in ref.files:
                    np.testing.assert_array_equal(ref[key],extra[key][:2],strict=True)
        uses = np.flatnonzero(three["chosen"]==2)
    three,two,random = (summary[k] for k in ("Three","Error","RandomThree"))
    gain = three["mean_joint"]-two["mean_joint"]
    lead = three["mean_joint"]-random["mean_joint"]
    advance = three["all_ends"] and lead>=10 and (not two["all_ends"] or gain>=10)
    return dict(arms=summary,lead=lead,gain=gain,advance=advance,common_episodes=stop,
                first_third_tick=int(uses[0])*500+1 if len(uses) else None)


def compare_writer(out,previous,arm):
    """Verify the common prefix against vm-00281, including the decision at divergence."""
    control = previous/"Three"
    folder = out/arm
    metadata = json.loads((folder/"info.json").read_text())
    require(metadata["margin"]==train.MARGINS[arm] and metadata["arm"]==arm, "Wrong recorded writer rule")
    reference_device = json.loads((control/"info.json").read_text())["device"]
    require(metadata["device"]==reference_device,"Different device from control")
    with np.load(control/"training.npz") as ref,np.load(folder/"training.npz") as data:
        np.testing.assert_array_equal(data["sha256"],ref["sha256"],strict=True)
        different = np.flatnonzero(data["chosen"]!=ref["chosen"])
        length = int(different[0]) if len(different) else len(ref["chosen"])
        np.testing.assert_array_equal(data["scores"][:length+1],ref["scores"][:length+1],strict=True)
        np.testing.assert_array_equal(data["losses"][:length],ref["losses"][:length],strict=True)
        chosen = data["chosen"]
        offers = data["scores"].sum(-1).argmin(1)[1:]!=chosen[:-1]
        held = offers & (chosen[1:]==chosen[:-1])
    for t in train.SAVES:
        if t>length*500:
            break
        with np.load(control/f"{t}.npz") as a,np.load(folder/f"{t}.npz") as b:
            for k in a.files:
                np.testing.assert_array_equal(a[k],b[k],strict=True)
    return dict(common_episodes=length,offers=int(offers.sum()),held=int(held.sum()))


def margins_result(out,previous,summary):
    ref = json.loads((previous/"summary.json").read_text())["arms"]["Three"]
    for arm in train.MARGINS:
        row = summary[arm]
        row["writer"] = compare_writer(out,previous,arm)
        row["gain"] = row["mean_joint"]-ref["mean_joint"]
        row["passes"] = row["all_ends"] and row["gain"]>=10
    return dict(arms=summary,control=ref,advance=summary["Quarter"]["passes"])


def audit(out,discs,vision,tape,source,capacity=False,margins=False,previous=None):
    hashes,episodes = stream(tape)
    codec,net = initial(vision,"cuda")
    summary = {}
    require(not margins or (not capacity and previous is not None),"Need the three-copy reference")
    arms = train.MARGINS if margins else (train.CAPACITY if capacity else train.ARMS)
    for arm in arms:
        folder = out/arm
        n = train.copies(arm)
        log = trace(folder,n,hashes)
        states(folder,n,discs,codec,net,episodes,log)
        if arm=="Single":
            standard(folder,source,log[2])
        summary[arm] = readings(folder,n,log[0])
        row = summary[arm]
        print(arm,row["first_pass"],row["mean_joint"],row["all_ends"],row["visits"],flush=True)
    if margins:
        return archive(out/"summary.json",margins_result(out,previous,summary),False)
    if capacity:
        return archive(out/"summary.json",capacity_result(out,summary),False)
    e = summary["Error"]
    lead = e["mean_joint"]-max(summary[k]["mean_joint"] for k in ("Single","Random"))
    archive(out/"summary.json",dict(arms=summary,lead=lead,advance=e["all_ends"] and lead>=10),False)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out","discs","vision","tape","source"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--capacity",action="store_true")
    p.add_argument("--margins",action="store_true")
    p.add_argument("--previous",type=Path)
    torch.use_deterministic_algorithms(True)
    audit(**vars(p.parse_args()))

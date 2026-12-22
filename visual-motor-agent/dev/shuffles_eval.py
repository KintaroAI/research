"""Task 00365. The candidate inventory may grow at different times per policy."""
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import repack_eval as E
from shuffles_inputs import ARMS


def evaluate(out,vision,discs,letter,ticks,arms,workers):
    E.require(workers>0 and len(set(arms))==len(arms),"Unexpected options")
    state,_ = E.original(discs,960000)
    frozen = state["weights"].numpy()
    inventory,unique,ids = {},{},None
    for arm in arms:
        current,predictors,inventory[arm] = E.inventory(out/arm,ticks,frozen)
        if ids is None:
            ids = current
        E.np.testing.assert_array_equal(current,ids,strict=True)
        unique.update(predictors)
    E.N.forecasts(out,vision,frozen,ids,unique)
    truth = E.C.letters.targets()
    truth["F"] = E.N.GLYPHS[E.N.I.exam()["future"][:,:,6]].reshape(896,16)
    E.C.cross_discs.cases()
    copy = E.C.court.measure(E.C.court.visible()[:,-1])

    def read(name):
        with E.np.load(out/"forecasts"/f"{name}.npz") as f:
            return E.N.unpack(f)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        cache = dict(zip(unique,pool.map(read,unique),strict=True))
    for arm,records in inventory.items():
        for (report,t),(names,key) in records.items():
            rows = E.N.table([cache[name] for name in names],key,truth,copy)
            E.archive(out/arm/f"{report}score_{t}.json",rows,False)
            print(arm,t,report or "visible",rows["Key"]["pct"]["DF"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out","vision","discs","letter"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--ticks",type=int,nargs="+",required=True)
    p.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    evaluate(**vars(p.parse_args()))

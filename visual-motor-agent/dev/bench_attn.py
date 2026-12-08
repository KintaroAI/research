"""Time the watching transformer's update and its dream step by the window and the tube (task 00159). Alone on one
GPU: a batch of random frames (the time does not depend on what is in them), a warm-up, then the mean over --n rounds.
One row of JSON on stdout.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ./venv/bin/python bench_attn.py --ctx 16 --tube 3

--prof: also the update's stages, if the library was built with -DVM_PROF (vmc_prof_print).
"""
import argparse
import ctypes
import json
import time

import numpy as np

import agent_lib
import cuda_lib
import online


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/W1_discs.json")
    ap.add_argument("--ctx", type=int, default=16, help="the window, ticks")
    ap.add_argument("--tube", type=int, default=0, help="model.attn_tube")
    ap.add_argument("--ages", type=int, default=0, help="model.attn_ages (0 every earlier tick, N the last N, -1 those 1, 2, 4, ... back)")
    ap.add_argument("--dense", action="store_true", help="a tube's attention computed for every pair and masked")
    ap.add_argument("--windows", type=int, default=8, help="windows an update (the life: the newest and 7 replayed)")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--step-windows", type=int, default=16, help="windows a dream step (the exam's --chunk); 0: not timed")
    ap.add_argument("--set", action="append", default=[], help="another override, e.g. model.n_layer=4")
    ap.add_argument("--prof", action="store_true")
    a = ap.parse_args()
    cfg = online.load_config(a.config, ["model.ctx=%d" % a.ctx, "model.attn_tube=%d" % a.tube,
                                        "model.attn_ages=%d" % a.ages] + a.set)
    agent = agent_lib.Agent(cfg["model"], seed=1)
    m = cuda_lib.CudaModel(agent)
    if a.dense:
        m.tube_dense(True)
    c = agent.config
    rng = np.random.default_rng(0)
    S, T, H = a.windows, c["ctx"], c["img"]

    def batch(S):
        img = np.repeat(rng.integers(0, 256, (S, T, H, H, 1), dtype=np.uint8), 3, -1)
        drv = rng.random((S, T, 2)).astype(np.float32)
        z3, z1 = np.zeros((S, T, 3), np.float32), np.zeros((S, T), np.float32)
        return img, drv, z3, z1, np.zeros((S, T), np.uint8), z3, None, drv

    b = batch(S)
    free0 = cuda_lib.device_free()
    for _ in range(3):
        m.set_batch(*b)
        m.update(cfg["ppo"], stats=False)
    m.sync()
    t0 = time.perf_counter()
    for _ in range(a.n):
        m.set_batch(*b)
        m.update(cfg["ppo"], stats=False)
    m.sync()
    upd = (time.perf_counter() - t0) / a.n
    row = dict(ctx=T, tube=a.tube, ages=a.ages, dense=int(a.dense), windows=S, tokens=T * agent_lib.uni_layout(c)["nt"], update_ms=round(1000 * upd, 2),
               update_gb=round((free0 - cuda_lib.device_free()) / 2 ** 30, 2))
    if a.step_windows:
        sb = batch(a.step_windows)
        for _ in range(2):
            m.forward_uni_step(sb[0], sb[1], sb[2], sb[4], T - 1, mode=2)
        m.sync()
        t0 = time.perf_counter()
        for _ in range(a.n):
            m.forward_uni_step(sb[0], sb[1], sb[2], sb[4], T - 1, mode=2)
        m.sync()
        row.update(step_windows=a.step_windows, step_ms=round(1000 * (time.perf_counter() - t0) / a.n, 2))
    print(json.dumps(row), flush=True)
    if a.prof:
        lib = cuda_lib.lib()
        if hasattr(lib, "vmc_prof_print"):
            lib.vmc_prof_print.restype = None
            lib.vmc_prof_print()
            ctypes.CDLL(None).fflush(None)
        else:
            print("no vmc_prof_print: build with -DVM_PROF")
    m.close()
    agent.close()


if __name__ == "__main__":
    main()

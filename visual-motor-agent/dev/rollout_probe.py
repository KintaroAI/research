"""Replay one archived checkpoint on the four open exams using the endpoint controls.

    ./venv/bin/python -Bu rollout_probe.py --id 183 --out DIR --world discs --arm Feed --seed 2 --step 25000

Add --check to verify the saved frames, scores and report without loading a network.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import rollout_sanity as S


def main(args):
    roots = S.R.sources(args.id, args.world, args.data, args.out)
    if args.arm not in roots:
        raise ValueError(f"Choose a vm-{args.id:05d} arm from {', '.join(roots)}")
    root = roots[args.arm]
    source, module, passes, cfg = S.R.settings(args.arm)
    run = root / f"{source}_s{args.seed}"
    info = json.loads((run / "info.json").read_text())
    if info["seed"] != args.seed or not 0 <= args.step <= info["config"]["online"]["steps"]:
        raise ValueError(f"Wrong seed or step for {run}")
    np.testing.assert_equal(info["config"]["model"], cfg)
    dest = args.out / "probe" / args.world / f"{args.arm}_s{args.seed}_{args.step}"
    replay = argparse.Namespace(out=dest, step=args.step, check=args.check)
    rows = []
    adapter = None
    threads = torch.get_num_threads()
    try:
        if not args.check:
            # Match the archived Eight CPU reduction order, as in rollout_sanity.worker.
            if args.id in (184, 188) and args.arm == "Eight":
                torch.set_num_threads(8)
            adapter = S.F.load_adapter(run, args.step, module, passes, device="cpu")
            np.testing.assert_equal(adapter.model.cfg, cfg)
        for name in S.E.EXAMS:
            exam = S.E.exam_for(info["config"]["env"], name)
            rows.extend(S.record(replay, args.world, root, args.arm, args.seed, name, exam, adapter))
    finally:
        if adapter is not None:
            adapter.close()
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
    results = dict(experiment=args.id, step=args.step, rows=rows)
    markdown = S.summary(rows, args.step).replace("# Endpoint checks", "# Post hoc checkpoint check", 1)
    if args.check:
        np.testing.assert_equal(json.loads((dest / "results.json").read_text()), results)
        np.testing.assert_equal((dest / "summary.md").read_text(), markdown)
        print("Recounted", len(rows), "rows")
    else:
        (dest / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        (dest / "summary.md").write_text(markdown)
    print(dest / "summary.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--id", type=int, choices=S.R.ARMS, required=True)
    p.add_argument("--out", type=Path, required=True, help="Experiment root containing discs and court")
    p.add_argument("--data", type=Path, default=S.E.DATA, help="Parent directory of reference experiments")
    p.add_argument("--world", choices=S.WORLDS, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, choices=(1, 2), required=True)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--check", action="store_true")
    main(p.parse_args())

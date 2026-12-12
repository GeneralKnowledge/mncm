"""Run the Phase 1a ladder (spec v2.2 §4.5, §4.9) and its evaluations, resumably.

Stage 1  seed 0, arms A and B: B0, B0lin, B1, B2, B3, B4 and the B4 ablations (adversary 0.1/0.3, l1=2, no L3,
         K1=1024); arm Bq (Qwen text, second experiment): B0 and B4.
Stage 2  seeds 1 and 2 for B0, B1 and the two best shared configurations per arm, chosen on VALIDATION R@5 only.
Stage 3  validation evaluation of every run; then the final evaluation (test + category-OOD + corruptions) of every run.
         The final sets are touched only here, after every training decision is fixed.
"""
import argparse, glob, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SHARED = {  # name suffix -> extra train args (all B2..B4 family, used to pick the best two)
    "B2": ["--rung", "B2"],
    "B3": ["--rung", "B3"],
    "B4": ["--rung", "B4"],
    "B4adv0.1": ["--rung", "B4", "--adv", "0.1"],
    "B4adv0.3": ["--rung", "B4", "--adv", "0.3"],
    "B4ell2": ["--rung", "B4", "--ell1", "2"],
    "B4noL3": ["--rung", "B4", "--levels", "2"],
    "B4K1024": ["--rung", "B4", "--k1", "1024"],
}
BASE = {"B0": ["--rung", "B0"], "B0lin": ["--rung", "B0lin"], "B1": ["--rung", "B1"]}


def sh(cmd, log):
    t = time.time()
    with open(log, "a") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
    print(f"{'OK  ' if rc == 0 else 'FAIL'} {time.time() - t:7.0f}s  {' '.join(cmd[-6:])}", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", default="30")
    ap.add_argument("--arms", default="A,B,Bq")
    ap.add_argument("--extra", default="", help="extra args for train.py, e.g. '--max_steps 40 --eval_every 20' for smoke tests")
    ap.add_argument("--stages", default="1,2,3")
    a = ap.parse_args()
    py = sys.executable
    runs, evals = f"{a.out}/runs", f"{a.out}/eval"
    os.makedirs(runs, exist_ok=True)
    os.makedirs(evals, exist_ok=True)
    log = f"{a.out}/ladder.log"
    common = ["--data", a.data, "--cache", a.cache, "--out", runs, "--epochs", a.epochs] + a.extra.split()
    fails = 0

    def train(arm, name, args, seed):
        nonlocal fails
        full = f"{arm}_{name}_s{seed}"
        if os.path.exists(f"{runs}/{full}.ckpt"):
            return
        fails += sh([py, "-I", f"{HERE}/train.py", "--arm", arm, "--name", full, "--seed", str(seed)] + args + common, log) != 0

    arms = a.arms.split(",")
    stages = a.stages.split(",")
    if "1" in stages:
        for arm in arms:
            todo = {"B0": BASE["B0"], "B4": SHARED["B4"]} if arm == "Bq" else {**BASE, **SHARED}
            for name, args in todo.items():
                train(arm, name, args, 0)
    best = {}
    if "2" in stages:
        for arm in [x for x in arms if x != "Bq"]:
            scores = {}
            for name in SHARED:
                p = f"{runs}/{arm}_{name}_s0.train.json"
                if os.path.exists(p):
                    scores[name] = json.load(open(p))["best_val_R5"]
            top2 = sorted(scores, key=lambda k: -scores[k])[:2]
            best[arm] = dict(val_R5_seed0=scores, chosen=top2)
            for seed in (1, 2):
                for name in ["B0", "B1"] + top2:
                    train(arm, name, (BASE | SHARED)[name], seed)
        json.dump(best, open(f"{a.out}/seed_selection.json", "w"), indent=1)
    if "3" in stages:
        ckpts = sorted(glob.glob(f"{runs}/*.ckpt"))
        for role in ("val", "final"):  # all validation evaluations first; final sets touched last
            for ck in ckpts:
                name = os.path.basename(ck)[:-5]
                if os.path.exists(f"{evals}/{name}.{role}.json"):
                    continue
                fails += sh([py, "-I", f"{HERE}/evaluate.py", "--data", a.data, "--cache", a.cache, "--ckpt", ck,
                             "--role", role, "--out", evals], log) != 0
        fails += sh([py, "-I", f"{HERE}/summarise.py", "--out", a.out], log) != 0
    print(f"ladder failures: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

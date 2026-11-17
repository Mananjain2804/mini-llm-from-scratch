"""M1.4 — Architecture ablations: change ONE thing vs the GPT-2 baseline, same budget, several seeds.

Run:  python scripts/run_ablations.py                       (7 variants x 3 seeds x ~3 min on a laptop CPU)
      python scripts/run_ablations.py --seeds 1 --config configs/ablation.yaml --max_iters 500   (quick look)

Every run uses configs/ablation.yaml with only the architecture switches changed. Because train.py re-seeds after
building the model and evaluates on fixed batches, the same seed means the same training batches and the same
eval batches across variants, so we compare *paired* differences (variant - baseline, per seed). That cancels
most of the seed noise.
Results are appended to checkpoints/ablation/results.json after every run (safe to interrupt) and printed as a
markdown table at the end.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from minillm import train
from minillm.model import GPT, GPTConfig
from minillm.utils import load_config

VARIANTS = {
    "baseline (GPT-2: learned pos, LayerNorm, GELU)": {},
    "+ RoPE": {"pos_emb": "rope"},
    "+ RMSNorm": {"norm": "rmsnorm"},
    "+ SwiGLU": {"mlp": "swiglu"},
    "+ QK-norm": {"qk_norm": True},
    "+ GQA (2 of 4 heads for k/v)": {"n_kv_head": 2},
    "RoPE + RMSNorm + SwiGLU (Llama-style)": {"pos_emb": "rope", "norm": "rmsnorm", "mlp": "swiglu"},
}


def fmt(xs):
    return f"{statistics.mean(xs):.4f} +/- {statistics.stdev(xs):.4f}" if len(xs) > 1 else f"{xs[0]:.4f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/ablation.yaml")
    p.add_argument("--seeds", type=int, nargs="+", default=[1337, 1338, 1339])
    p.add_argument("--max_iters", type=int, default=None, help="override the budget (also sets lr_decay_iters)")
    args = p.parse_args()

    out = Path("checkpoints/ablation")
    out.mkdir(parents=True, exist_ok=True)
    res_path = out / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else []
    done = {(r["variant"], r["seed"]) for r in results}

    for i, (name, over) in enumerate(VARIANTS.items()):
        for seed in args.seeds:
            if (name, seed) in done:
                continue
            argv = [args.config, f"--out_dir={str(out / f'v{i}_s{seed}')!r}", f"--seed={seed}"]
            argv += [f"--{k}={v!r}" for k, v in over.items()]
            if args.max_iters:
                argv += [f"--max_iters={args.max_iters}", f"--lr_decay_iters={args.max_iters}"]
            t0 = time.time()
            losses = train.main(argv)
            n_params = GPT(GPTConfig.from_dict(load_config(argv))).num_params()
            results.append(dict(variant=name, seed=seed, val=losses["val"], train=losses["train"],
                                params=n_params, seconds=time.time() - t0))
            res_path.write_text(json.dumps(results, indent=1))
            print(f"### {name} | seed {seed} | val {losses['val']:.4f} | {time.time() - t0:.0f}s", flush=True)

    base = {r["seed"]: r["val"] for r in results if r["variant"] == next(iter(VARIANTS))}
    print("\n| variant | params | val loss (mean +/- std) | delta val vs baseline (paired) | train loss | time/run |")
    print("|---|---:|---:|---:|---:|---:|")
    for name in VARIANTS:
        rs = [r for r in results if r["variant"] == name]
        if not rs:
            continue
        deltas = [r["val"] - base[r["seed"]] for r in rs if r["seed"] in base]
        print(f"| {name} | {rs[0]['params']:,} | {fmt([r['val'] for r in rs])} | "
              f"{fmt(deltas) if deltas and name != next(iter(VARIANTS)) else '-'} | "
              f"{fmt([r['train'] for r in rs])} | {statistics.mean(r['seconds'] for r in rs):.0f}s |")


if __name__ == "__main__":
    main()

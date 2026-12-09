"""Loop set: revisit_eval results split by the pair's actual absence, and the paired difference between two models.

    python absence_split.py RESULT.json PAIRS.json [PAIRS.json ...] --a "MemCWM" --b "MemCWM, no memory"
        [--bins 30,60,90] [--out SPLIT.json]

Aggregation as revisit_eval.py: a metric is averaged over a clip's pairs (in the bin), then
over clips; 95 % CI by bootstrap over clips (2000 resamples, seed 0). Bins: [30, 60), [60, 90), [90, inf) s by default,
plus "all" (every pair). Paired difference A - B: per clip, mean over the clip's pairs of A minus mean of B (the same
pairs: a pair enters only if both models have the metric), then mean over clips with a bootstrap CI over clips.
Metrics: cons_lpips, cons_psnr, fid_lpips, fid_psnr, revisit and gain (the last two only exist on close-pose pairs).
"""
import json
import sys

import numpy as np

argv = sys.argv[1:]


def opt(name, default=None):
    if name in argv:
        k = argv.index(name)
        v = argv[k + 1]
        del argv[k:k + 2]
        return v
    return default


A, B = opt("--a", "MemCWM"), opt("--b", "MemCWM, no memory")
edges = [float(x) for x in opt("--bins", "30,60,90").split(",")]
out = opt("--out")
res, pair_files = json.load(open(argv[0])), argv[1:]
ab = {}
for f in pair_files:
    for c, v in json.load(open(f))["clips"].items():
        for p in v["pairs"]:
            ab[(c, p["i"], p["j"])] = p["absence_s"]
bins = {"all": lambda a: True}
for lo, hi in zip(edges, edges[1:] + [float("inf")]):
    bins[f"{lo:g}-{hi:g}s" if hi < float("inf") else f">={lo:g}s"] = (lambda lo, hi: lambda a: lo <= a < hi)(lo, hi)
below = edges[0]
bins[f"<{below:g}s"] = lambda a: a < below
METRICS = ("cons_lpips", "cons_psnr", "fid_lpips", "fid_psnr", "revisit", "gain")


def boot(x, seed=0):
    x = np.asarray(x, float)
    if not len(x):
        return dict(mean=None, lo=None, hi=None, n=0)
    rng = np.random.default_rng(seed)
    b = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return dict(mean=float(x.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=int(len(x)))


def clip_means(name, key, sel):
    per = res["per_pair"][name]
    out_, npairs = {}, 0
    for c, recs in per.items():
        v = [r[key] for r in recs if sel(ab[(c, r["i"], r["j"])]) and r.get(key) is not None]
        npairs += len(v)
        if v:
            out_[c] = float(np.mean(v))
    return out_, npairs


summary = {"per_model": {}, "paired": {}, "pairs_per_bin": {}}
for name in res["per_pair"]:
    summary["per_model"][name] = {}
    for bname, sel in bins.items():
        summary["per_model"][name][bname] = {}
        for key in METRICS:
            cm, n = clip_means(name, key, sel)
            d = boot(list(cm.values()))
            d["n_pairs"] = n
            summary["per_model"][name][bname][key] = d
for bname, sel in bins.items():
    summary["pairs_per_bin"][bname] = sum(sel(a) for a in ab.values())
    summary["paired"][bname] = {}
    for key in METRICS:
        pa, pb = res["per_pair"][A], res["per_pair"][B]
        diffs = []
        for c in pa:
            rb = {(r["i"], r["j"]): r for r in pb.get(c, [])}
            both = [(r[key], rb[(r["i"], r["j"])][key]) for r in pa[c]
                    if sel(ab[(c, r["i"], r["j"])]) and r.get(key) is not None
                    and (r["i"], r["j"]) in rb and rb[(r["i"], r["j"])].get(key) is not None]
            if both:
                x = np.array(both)
                diffs.append(float(x[:, 0].mean() - x[:, 1].mean()))
        summary["paired"][bname][key] = boot(diffs)


def fmt(d, nd=3):
    return "-" if d["mean"] is None else f"{d['mean']:.{nd}f} [{d['lo']:.{nd}f},{d['hi']:.{nd}f}]"


bn = list(bins)
print("pairs per bin:", summary["pairs_per_bin"])
print("\n| model | " + " | ".join(f"cons LPIPS {b}" for b in bn) + " |")
print("|---|" + "---|" * len(bn))
for name in res["per_pair"]:
    print(f"| {name} | " + " | ".join(f"{fmt(summary['per_model'][name][b]['cons_lpips'])} "
                                     f"(n={summary['per_model'][name][b]['cons_lpips']['n']})" for b in bn) + " |")
print(f"\nPaired difference {A} - {B} (per clip, then mean over clips, 95% bootstrap CI over clips):")
print("| metric | " + " | ".join(bn) + " |")
print("|---|" + "---|" * len(bn))
for key in METRICS:
    print(f"| {key} | " + " | ".join(f"{fmt(summary['paired'][b][key])} (n={summary['paired'][b][key]['n']})" for b in bn)
          + " |")
if out:
    json.dump(summary, open(out, "w"), indent=1)

"""Per-frame fidelity to ground truth over time, one implementation for every model (companion of revisit_eval.py).

    python bench/fidelity_eval.py --dataset DATASET_DIR --models MODELS.json --clips c1 c2 ... \
        --out RESULT.json [--max-sec 20] [--step 6] [--bin 5] [--device cuda]

MODELS.json as revisit_eval.py ({"name": {"video": ".../{clip}/take.mp4", "fps": 24, "gt_rows": [a, b]}}).
Every model is scored on the same ground-truth frames (every STEP-th frame, up to the shortest model output and
--max-sec), at 672x384 on the rows every model covers, frames matched by timestamp:
  * static LPIPS / PSNR: fine-proxy static pixels (no sky, people, animals, vehicles; dilated 2 px), as revisit_eval;
  * frame LPIPS: the whole frame (common rows);
  * colour shift dE: distance between the mean Lab colours of the frame and of ground truth.
Aggregation: mean over a clip's frames per time bin, then over clips (the per-clip numbers are kept).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from revisit_eval import GT_FPS, H, W, Clip, Metrics, read_frames


def n_gt_frames(m, c):
    v = Path(m["video"].format(clip=c))
    if not v.exists():
        return None
    with av.open(str(v)) as cc:
        n = cc.streams.video[0].frames or sum(1 for _ in cc.decode(video=0))
    return int(math.floor((n - 1) / float(m.get("fps", GT_FPS)) * GT_FPS)) + 1


def mean_lab(x, region):
    return cv2.cvtColor(x[region][None].astype(np.float32) / 255, cv2.COLOR_RGB2LAB).reshape(-1, 3).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-sec", type=float, default=1e9)
    ap.add_argument("--before-first-return", type=Path, nargs="*", default=None,
                    help="pair files: score each clip only on frames before its first return frame (first-visit fidelity)")
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--bin", type=float, default=5.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    models = {"Ground truth": dict(video=str(a.dataset / "{clip}" / "rgb.mp4"), fps=GT_FPS)}
    models.update(json.load(open(a.models)))
    top = max(m.get("gt_rows", [0, 1])[0] for m in models.values())
    bot = min(m.get("gt_rows", [0, 1])[1] for m in models.values())
    lef = max(m.get("gt_cols", [0, 1])[0] for m in models.values())
    rig = min(m.get("gt_cols", [0, 1])[1] for m in models.values())
    rows = np.zeros((H, W), bool)                                          # the common region (rows x columns)
    rows[int(math.ceil(top * H)):int(math.floor(bot * H)), int(math.ceil(lef * W)):int(math.floor(rig * W))] = True
    M = Metrics(a.device)
    per = {n: {} for n in models if n != "Ground truth"}
    first_ret = {}
    for f in a.before_first_return or []:
        for c, v in json.load(open(f))["clips"].items():
            if v["pairs"]:
                first_ret[c] = min(p["j"] for p in v["pairs"])
    limits = {}
    for c in a.clips:
        ns = [n_gt_frames(m, c) for m in models.values()]
        if any(n is None for n in ns):
            print(f"skip {c}: missing " + ", ".join(k for k, n in zip(models, ns) if n is None), flush=True)
            continue
        lim = min(min(ns), int(a.max_sec * GT_FPS))
        if a.before_first_return:
            lim = min(lim, first_ret.get(c, lim))
        limits[c] = lim
        ts = list(range(0, lim, a.step))
        cl = Clip(a.dataset / c)
        gt = read_frames(cl.d / "rgb.mp4", set(ts))
        for name, m in models.items():
            if name == "Ground truth":
                continue
            fps = float(m.get("fps", GT_FPS))
            to_model = lambda t: int(round(t / GT_FPS * fps))
            fr = read_frames(Path(m["video"].format(clip=c)), {to_model(t) for t in ts}, tuple(m.get("gt_rows", [0, 1])), tuple(m.get("gt_cols", [0, 1])))
            recs = []
            for t in ts:
                x = fr.get(to_model(t))
                if x is None:
                    continue
                st = M.masked(x, gt[t], cl.static(t) & rows)
                full = float(M.lpips_map(x, gt[t])[rows].mean())
                de = float(np.linalg.norm(mean_lab(x, rows) - mean_lab(gt[t], rows)))
                recs.append(dict(t=t / GT_FPS, s_lpips=st and st["lpips"], s_psnr=st and st["psnr"], f_lpips=full, de=de))
            per[name][c] = recs
            print(f"{c} {name}: {len(recs)} frames up to {lim / GT_FPS:.1f}s", flush=True)

    keys = ("s_lpips", "s_psnr", "f_lpips", "de")
    horizon = max(limits.values()) / GT_FPS if limits else 0
    bins = [(b, min(b + a.bin, horizon)) for b in np.arange(0, horizon, a.bin)]

    def agg(name, lo, hi):
        out = {}
        for k in keys:
            cm = [np.mean([r[k] for r in recs if lo <= r["t"] < hi and r[k] is not None])
                  for recs in per[name].values() if any(lo <= r["t"] < hi and r[k] is not None for r in recs)]
            out[k] = dict(mean=float(np.mean(cm)), n_clips=len(cm)) if cm else None
        return out

    summary = {n: dict(all=agg(n, 0, 1e9), bins={f"{lo:.0f}-{hi:.0f}": agg(n, lo, hi) for lo, hi in bins}) for n in per}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(rows_fraction=[top, bot], cols_fraction=[lef, rig], limits=limits, step=a.step, summary=summary, per_frame=per),
              open(a.out, "w"), indent=1)
    lines = ["| model | static LPIPS | static PSNR | frame LPIPS | dE | frame LPIPS per bin |", "|---|---|---|---|---|---|"]
    f = lambda d, p=3: "—" if not d else f"{d['mean']:.{p}f}"
    for n, s in summary.items():
        lines.append(f"| {n} | {f(s['all']['s_lpips'])} | {f(s['all']['s_psnr'], 2)} | {f(s['all']['f_lpips'])} | "
                     f"{f(s['all']['de'], 1)} | " + " ".join(f(b["f_lpips"], 2) for b in s["bins"].values()) + " |")
    Path(str(a.out).replace(".json", ".md")).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Revisit metrics of the paper (consistency, fidelity, Revisit, Gain), one implementation for every model.

    python bench/revisit_eval.py --dataset DATASET_DIR --pairs PAIRS.json [PAIRS2.json ...] \
        --models MODELS.json --out RESULT.json [--device cuda] [--clips clip_a clip_b ...]

MODELS.json maps a row name to how its videos are found:
    {"Ours (4-step)": {"video": "/.../ours/dmd7_ema400/s42/{clip}/take.mp4", "fps": 24},
     "Streaming CWM": {"video": "/.../scwm/{clip}__s0.mp4", "fps": 24},
     "Memorizon":     {"video": "/.../{clip}.mp4", "fps": 16, "gt_rows": [0.01875, 0.98125]}}
The row "Ground truth" is added automatically (the dataset's rgb.mp4): the ceiling.
"gt_rows" = which rows of the ground-truth frame the model's output covers (fractions; default [0, 1] = full frame,
e.g. a model that centre-crops 1344x768 to 1280x704 covers rows 14/768 .. 754/768); "gt_cols" likewise for columns
(a model that crops 32 px on each side without resizing covers columns 32/1344 .. 1312/1344). Every metric is computed
on the INTERSECTION of the rows and columns all listed models cover, at 672x384 (the training resolution), frames matched by timestamp.

Per return pair (i, j) of revisit_pairs.py:
  * static mask of a frame: fine-proxy pixels with depth > 0 that are not sky / human / animal / vehicle (dilated by
    2 px at proxy resolution), restricted to the common rows;
  * FIDELITY (vs ground truth, revisit frame j): PSNR and LPIPS (AlexNet, spatial map averaged over the mask);
  * CONSISTENCY (the model against itself): the model's first-visit frame i is warped into view j with ground-truth
    geometry (backward warp through the fine depth of j, cameras of i and j, occlusion test against the depth of i,
    static in both); LPIPS / PSNR between the warped frame and the model's frame j on the valid pixels;
  * REVISIT / GAIN (Memorizon): Pearson correlation of the model's frames i and j over the common rows, for pairs with
    close poses (<= 2 m, <= 20 deg); GAIN = REVISIT minus the mean correlation of the pair's control pairs (same gap,
    no co-visibility).
Aggregation: mean over a clip's pairs, then over clips; 95 % CI by bootstrap over clips (2000 resamples, seed 0).
Breakdowns: all / mid-path / start-pose / absence tier.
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
import torch.nn.functional as F

W, H, GT_FPS = 672, 384, 24.0
FX = 826.4 * W / 1344
CX, CY = W / 2, H / 2
DEPTH_TOL = (0.05, 0.15)
DYNAMIC = (1, 8, 9, 10)                      # sky, human, animal, vehicle


# ------------------------------------------------------------------ geometry
def basis(rot):
    p, y = math.radians(rot[0]), math.radians(rot[1])
    f = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)])
    r = np.array([-math.sin(y), math.cos(y), 0.0])
    u = np.array([-math.sin(p) * math.cos(y), -math.sin(p) * math.sin(y), math.cos(p)])
    return f, r, u


class Clip:
    def __init__(self, d: Path):
        self.d = d
        self.cams = json.loads((d / "cameras.json").read_text())["frames"]

    def depth(self, t):                                                      # [H, W] metres (2x upsampled proxy)
        z = np.frombuffer((self.d / "conditions" / f"{t:06d}.depth.f32").read_bytes(), "<f4").reshape(192, 336)
        return np.repeat(np.repeat(z, 2, 0), 2, 1)

    def static(self, t):
        s = cv2.imread(str(self.d / "conditions" / f"{t:06d}.semantic_id.png"), cv2.IMREAD_GRAYSCALE)
        z = np.frombuffer((self.d / "conditions" / f"{t:06d}.depth.f32").read_bytes(), "<f4").reshape(192, 336)
        dyn = np.isin(s, DYNAMIC) | (z <= 1e-3)
        dyn = cv2.dilate(dyn.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        m = ~dyn
        return np.repeat(np.repeat(m, 2, 0), 2, 1)

    def warp_grid(self, i, j):
        """Grid sampling frame i into view j, and the valid mask in view j."""
        zj, zi = self.depth(j), self.depth(i)
        fj, rj, uj = basis(self.cams[j]["rot"]); fi, ri, ui = basis(self.cams[i]["rot"])
        lj, li = np.array(self.cams[j]["loc"]), np.array(self.cams[i]["loc"])
        ys, xs = np.mgrid[0:H, 0:W] + 0.5
        a, b = (xs - CX) / FX, -(ys - CY) / FX
        X = lj + zj[..., None] * (fj + a[..., None] * rj + b[..., None] * uj)
        rel = X - li
        z = rel @ fi
        u = CX + FX * (rel @ ri) / np.maximum(z, 1e-6)
        v = CY - FX * (rel @ ui) / np.maximum(z, 1e-6)
        inb = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        ui_, vi_ = np.clip(u.astype(int), 0, W - 1), np.clip(v.astype(int), 0, H - 1)
        occ_ok = np.abs(zi[vi_, ui_] - z) < DEPTH_TOL[0] * z + DEPTH_TOL[1]
        valid = inb & occ_ok & (zj > 1e-3) & self.static(j) & self.static(i)[vi_, ui_]
        grid = np.stack([2 * u / W - 1, 2 * v / H - 1], -1).astype(np.float32)
        return grid, valid


# ------------------------------------------------------------------ video io
def read_frames(path: Path, idx: set[int], gt_rows=(0.0, 1.0), gt_cols=(0.0, 1.0)) -> dict[int, np.ndarray]:
    """Frames idx (model frame numbers) resized so that they line up with the ground-truth frame at W x H: a model that
    covers rows [a, b] of the GT frame is resized to W x (b-a)*H and pasted at those rows (rest zero)."""
    out = {}
    a, b = gt_rows
    hh = int(round((b - a) * H)); top = int(round(a * H))
    ww = int(round((gt_cols[1] - gt_cols[0]) * W)); left = int(round(gt_cols[0] * W))
    with av.open(str(path)) as c:
        for n, f in enumerate(c.decode(video=0)):
            if n in idx:
                im = cv2.resize(f.to_ndarray(format="rgb24"), (ww, hh), interpolation=cv2.INTER_AREA)
                full = np.zeros((H, W, 3), np.uint8); full[top:top + hh, left:left + ww] = im
                out[n] = full
            if n >= max(idx):
                break
    return out


# ------------------------------------------------------------------ metrics
class Metrics:
    def __init__(self, device):
        import lpips
        self.dev = device
        self.net = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(device).eval()

    @torch.no_grad()
    def lpips_map(self, x, y):
        t = lambda im: torch.from_numpy(im).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(self.dev)
        return self.net(t(x), t(y))[0, 0].cpu().numpy()

    def masked(self, x, y, m):
        if m.sum() < 500:
            return None
        lp = float(self.lpips_map(x, y)[m].mean())
        mse = float(((x.astype(np.float32) - y.astype(np.float32)) ** 2)[m].mean())
        return dict(lpips=lp, psnr=10 * math.log10(255 ** 2 / max(mse, 1e-6)))


def pearson(x, y, rows):
    a = x[rows].astype(np.float64).ravel(); b = y[rows].astype(np.float64).ravel()
    a -= a.mean(); b -= b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))


def bootstrap(vals, n=2000, seed=0):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)])
    if len(v) == 0:
        return None
    rng = np.random.default_rng(seed)
    bs = rng.choice(v, (n, len(v))).mean(1)
    return dict(mean=float(v.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=int(len(v)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, nargs="+", required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--clips", nargs="*", default=None)
    a = ap.parse_args()
    pairs = {}
    for p in a.pairs:
        pairs.update(json.load(open(p))["clips"])
    models = {"Ground truth": dict(video=str(a.dataset / "{clip}" / "rgb.mp4"), fps=GT_FPS)}
    models.update(json.load(open(a.models)))
    top = max(m.get("gt_rows", [0, 1])[0] for m in models.values())
    bot = min(m.get("gt_rows", [0, 1])[1] for m in models.values())
    lef = max(m.get("gt_cols", [0, 1])[0] for m in models.values())
    rig = min(m.get("gt_cols", [0, 1])[1] for m in models.values())
    rows = np.zeros((H, W), bool)                                          # the common region (rows x columns)
    rows[int(math.ceil(top * H)):int(math.floor(bot * H)), int(math.ceil(lef * W)):int(math.floor(rig * W))] = True
    M = Metrics(a.device)
    clips = [c for c in sorted(pairs) if (a.clips is None or c in a.clips)]

    def n_gt_frames(m, c):
        v = Path(m["video"].format(clip=c))
        if not v.exists():
            return None
        with av.open(str(v)) as cc:
            n = cc.streams.video[0].frames or sum(1 for _ in cc.decode(video=0))
        return int(math.floor((n - 1) / float(m.get("fps", GT_FPS)) * GT_FPS)) + 1
    # every model is scored on the SAME pairs: only pairs whose frames all models have (controls likewise)
    limit, dropped = {}, 0
    for c in clips:
        ns = [n_gt_frames(m, c) for m in models.values()]
        limit[c] = min(n for n in ns if n is not None) if any(n is not None for n in ns) else 0
        keep = []
        for p in pairs[c]["pairs"]:
            if max(p["i"], p["j"]) < limit[c]:
                p = dict(p, controls=[cp for cp in p["controls"] if max(cp["i"], cp["j"]) < limit[c]])
                keep.append(p)
            else:
                dropped += 1
        pairs[c] = dict(pairs[c], pairs=keep)
    print(f"common frame limit per clip applied; {dropped} pairs dropped", flush=True)
    per = {name: {} for name in models}                                  # name -> clip -> list of pair records
    for c in clips:
        cl = Clip(a.dataset / c); P = pairs[c]["pairs"]
        if not P:
            continue
        need = set()
        for p in P:
            need |= {p["i"], p["j"]} | {x for cp in p["controls"] for x in (cp["i"], cp["j"])}
        geo = {(p["i"], p["j"]): cl.warp_grid(p["i"], p["j"]) for p in P}
        gt = read_frames(cl.d / "rgb.mp4", need)
        for name, m in models.items():
            vid = Path(m["video"].format(clip=c))
            if not vid.exists():
                print(f"missing {name} {c}", flush=True); continue
            fps = float(m.get("fps", GT_FPS))
            to_model = lambda t: int(round(t / GT_FPS * fps))
            fr = read_frames(vid, {to_model(t) for t in need}, tuple(m.get("gt_rows", [0, 1])), tuple(m.get("gt_cols", [0, 1])))
            get = lambda t: fr.get(to_model(t))
            recs = []
            for p in P:
                i, j = p["i"], p["j"]
                gi, gj = get(i), get(j)
                if gi is None or gj is None:
                    continue
                stat_j = cl.static(j) & rows
                fid = M.masked(gj, gt[j], stat_j)
                grid, valid = geo[(i, j)]
                warped = F.grid_sample(torch.from_numpy(gi).permute(2, 0, 1)[None].float(),
                                       torch.from_numpy(grid)[None], mode="bilinear", align_corners=False)[0]
                warped = warped.permute(1, 2, 0).clamp(0, 255).byte().numpy()
                cons = M.masked(warped, gj, valid & rows)
                r = dict(i=i, j=j, kind=p["kind"], tier=p["tier"], close=p["close"],
                         fid_lpips=fid and fid["lpips"], fid_psnr=fid and fid["psnr"],
                         cons_lpips=cons and cons["lpips"], cons_psnr=cons and cons["psnr"])
                if p["close"]:
                    rv = pearson(gi, gj, rows)
                    ctl = [pearson(get(cp["i"]), get(cp["j"]), rows) for cp in p["controls"]
                           if get(cp["i"]) is not None and get(cp["j"]) is not None]
                    r.update(revisit=rv, gain=(rv - float(np.mean(ctl))) if ctl else None)
                recs.append(r)
            per[name][c] = recs
            print(f"{c} {name}: {len(recs)} pairs", flush=True)

    def summarise(sel):
        res = {}
        for name in models:
            row = {}
            for key in ("fid_lpips", "fid_psnr", "cons_lpips", "cons_psnr", "revisit", "gain"):
                clip_means = []
                for c, recs in per[name].items():
                    v = [r[key] for r in recs if sel(r) and r.get(key) is not None]
                    if v:
                        clip_means.append(float(np.mean(v)))
                row[key] = bootstrap(clip_means)
            res[name] = row
        return res

    splits = {"all": lambda r: True, "close": lambda r: r["close"], "mid": lambda r: r["kind"] == "mid", "start": lambda r: r["kind"] == "start",
              "5-10": lambda r: r["tier"] == "5-10", "10-20": lambda r: r["tier"] == "10-20",
              ">=20": lambda r: r["tier"] == ">=20"}
    out = dict(rows_fraction=[top, bot], cols_fraction=[lef, rig], models=list(models), frame_limit=limit, pairs_dropped=dropped, splits={k: summarise(f) for k, f in splits.items()},
               per_pair=per)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    # short markdown table
    lines = ["| model | fid LPIPS | fid PSNR | cons LPIPS | cons PSNR | Revisit | Gain |", "|---|---|---|---|---|---|---|"]
    fmt = lambda d: "—" if not d else f"{d['mean']:.3f} [{d['lo']:.3f},{d['hi']:.3f}]"
    for name, row in out["splits"]["all"].items():
        lines.append(f"| {name} | " + " | ".join(fmt(row[k]) for k in
                     ("fid_lpips", "fid_psnr", "cons_lpips", "cons_psnr", "revisit", "gain")) + " |")
    Path(str(a.out).replace(".json", ".md")).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

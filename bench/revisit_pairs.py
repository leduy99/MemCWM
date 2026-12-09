"""Frozen revisit pairs (one definition for every dataset), computed from ground-truth geometry only.

    python bench/revisit_pairs.py --clips CLIP_DIR... --out PAIRS.json [--sub conditions]

A clip dir holds the fine proxy (conditions/: depth.f32 + semantic_id.png, CWM format), cameras.json (UE convention) and
rgb.mp4 (memcwm/clip.py). The pairs of the paper's three sets are in bench/data/*_pairs.json.

Definition (frames at 24 fps; anchors every 0.5 s):
  * the anchor's static surface: 600 points sampled from pixels with depth < 80 m that are not sky, human, animal or
    vehicle;
  * share_i(t): fraction of those points visible in frame t (in view and passing the occlusion test of memcwm.memory);
  * a RETURN of anchor i is a maximal run of frames with share >= 0.30 that starts after a run of >= 5 s with
    share < 0.05 (the surface was out of view); its frame j is the frame of the run whose camera is closest to the anchor's (distance + heading/10 deg);
  * absence = length of that out-of-view run; tier: 5-10 s, 10-20 s, >= 20 s;
  * kind: "start" if the anchor lies in the first 2 s of the clip (the first frame alone can help), else "mid";
  * pose: camera distance and heading difference between i and j are stored; "close" = <= 2 m and <= 20 deg (the
    subset on which pixel correlation without warping is meaningful, Memorizon's Revisit / Gain);
  * one pair per (anchor, return); near-duplicate pairs (anchors within 1 s sharing a return within 1 s) are merged.
CONTROL pairs (for Gain): for each pair, a pair (a, b) of the same clip with b - a equal to j - i (+-0.25 s) and
share_a(b) < 0.05 (no co-visibility); up to 3 per pair, chosen with a fixed seed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from memcwm import memory as M

FPS = 24.0
STATIC_EXCLUDE = (1, 8, 9, 10)          # sky, human, animal, vehicle


def setup(clip: Path, sub: str):
    n = len(json.loads((clip / "cameras.json").read_text())["frames"])
    n = min(n, len(list((clip / sub).glob("*.depth.f32"))))
    geo = M.Geometry(clip, n, "cpu", sub=sub)
    import cv2
    sem = np.stack([cv2.imread(str(clip / sub / f"{t:06d}.semantic_id.png"), cv2.IMREAD_GRAYSCALE) for t in range(n)])
    return geo, torch.from_numpy(sem), n


def points(geo, sem, i, k=600, seed=0):
    X, d2, ok2, kind2 = geo._target(i)
    s2 = sem[i].repeat_interleave(2, 0).repeat_interleave(2, 1)
    good = ok2 & (kind2 == M.K_STATIC) & (d2 < 80)
    for c in STATIC_EXCLUDE:
        good &= s2 != c
    ys, xs = torch.nonzero(good, as_tuple=True)
    if len(ys) < 200:
        return None
    sel = torch.randperm(len(ys), generator=torch.Generator().manual_seed(seed + i))[:k]
    return X[ys[sel], xs[sel]]


def share_curve(geo, P):
    """[n] fraction of P visible in each frame (vectorised over frames in blocks)."""
    n = geo.loc.shape[0]
    out = torch.zeros(n)
    for a in range(0, n, 64):
        b = min(n, a + 64)
        rel = P[None] - geo.loc[a:b, None]                                        # [B, P, 3]
        z = (rel * geo.fwd[a:b, None]).sum(-1)
        u = M.CX + M.FX * (rel * geo.right[a:b, None]).sum(-1) / z
        v = M.CY - M.FX * (rel * geo.up[a:b, None]).sum(-1) / z
        inb = (z > 0.1) & (u >= 0) & (u < M.W) & (v >= 0) & (v < M.H)
        ui = (u.clamp(0, M.W - 1) / 2).long(); vi = (v.clamp(0, M.H - 1) / 2).long()
        Hd, Wd = geo.depth.shape[1:]
        flat = geo.depth[a:b].reshape(b - a, -1)
        dk = flat.gather(1, vi * Wd + ui)                                          # [B, P]
        out[a:b] = (inb & ((dk - z).abs() < M.DEPTH_TOL[0] * z + M.DEPTH_TOL[1])).float().mean(-1)
    return out.numpy()


def heading(geo, t):
    f = geo.fwd[t]
    return math.degrees(math.atan2(float(f[1]), float(f[0])))


def returns(share, i, absent=0.05, back=0.30, min_abs=5.0):
    """(start, end, absence_s) for every return run of anchor i. A return starts when share reaches `back` again after a run of
    >= min_abs seconds below `absent` (frames in between, rising from `absent` to `back`, do not reset the run)."""
    out, n = [], len(share)
    abs_run, best_abs, t = 0, 0, i + 1
    while t < n:
        if share[t] < absent:
            abs_run += 1; best_abs = max(best_abs, abs_run); t += 1; continue
        abs_run = 0
        if share[t] >= back:
            if best_abs >= min_abs * FPS:
                end = t
                while end < n and share[end] >= back:
                    end += 1
                out.append((t, end, best_abs / FPS)); t = end
            else:
                t += 1
            best_abs = 0
            continue
        t += 1
    return out


def tier(a):
    return "5-10" if a < 10 else ("10-20" if a < 20 else ">=20")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sub", default="conditions")
    ap.add_argument("--anchor-step", type=float, default=0.5)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    result = dict(definition=__doc__.split("Definition")[1].strip(), clips={})
    for clip in a.clips:
        geo, sem, n = setup(clip, a.sub)
        curves, pairs = {}, []
        for i in range(0, n - int(5 * FPS), int(a.anchor_step * FPS)):
            P = points(geo, sem, i)
            if P is None:
                continue
            s = share_curve(geo, P); curves[i] = s
            for t0, t1, ab in returns(s, i):
                # the return frame: the frame of the run whose camera is closest to the anchor's (1 m ~ 10 deg)
                cand = []
                for k in range(t0, t1):
                    dk_ = float(torch.linalg.norm(geo.loc[k] - geo.loc[i]))
                    hk = abs((heading(geo, k) - heading(geo, i) + 180) % 360 - 180)
                    cand.append((dk_ + hk / 10.0, k, dk_, hk))
                _, j, dist, dh = min(cand)
                pairs.append(dict(i=i, j=int(j), gap_s=(j - i) / FPS, absence_s=ab, tier=tier(ab),
                                  kind="start" if i < 2 * FPS else "mid", share=float(s[j]), dist_m=dist,
                                  dyaw_deg=dh, close=bool(dist <= 2.0 and dh <= 20.0)))
        merged = []                                          # drop near duplicates
        for p in sorted(pairs, key=lambda p: -p["share"]):
            if not any(abs(p["i"] - q["i"]) <= FPS and abs(p["j"] - q["j"]) <= FPS for q in merged):
                merged.append(p)
        merged.sort(key=lambda p: (p["i"], p["j"]))
        anchors = sorted(curves)
        for p in merged:                                     # control pairs at the same gap, no co-visibility
            gap, ctrl = p["j"] - p["i"], []
            cand = [x for x in anchors if x + gap < n and curves[x][x + gap] < 0.05]
            for x in rng.permutation(cand)[:3]:
                ctrl.append(dict(i=int(x), j=int(x + gap)))
            p["controls"] = ctrl
        result["clips"][clip.name] = dict(frames=n, pairs=merged)
        tiers = {t: sum(p["tier"] == t for p in merged) for t in ("5-10", "10-20", ">=20")}
        print(clip.name, "pairs", len(merged), tiers, "mid", sum(p["kind"] == "mid" for p in merged),
              "close", sum(p["close"] for p in merged), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

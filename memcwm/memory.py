"""Proxy-anchored appearance memory: frames the renderer already drew, read back through proxy depth and camera pose.

Memory is the take so far: one keyframe every KEY frames, with the proxy depth, classes and camera of that frame. To read
it for a target frame, every target pixel is lifted to 3D with the target's own proxy depth, projected into the
keyframes, and kept where a keyframe really saw the same surface (occlusion test on depth, same kind of surface). No
geometry is estimated: the code world model already holds depth and pose.

What is stored and read
  static world   every pixel with depth that is not a person or an animal
  vehicles       only when the same object is at the same place in both views (a vehicle pixel must land on a vehicle
                 pixel at the same depth; one that moved fails the test by itself)
  sky            no depth: looked up by viewing direction
  never          people and animals (dilated: the coarse proxy's silhouettes are smaller than the real ones)

Standard read (read_revisit): memory only on surfaces the renderer can no longer see in its recent past (not seen in
the recent keyframes, or seen there only from much farther), coloured from an old keyframe that saw them at adequate
resolution, with a mip pyramid against aliasing when the source is closer than the target. A segment uses memory only
when such revisited surfaces cover at least GATE of its usable pixels (the revisit gate).

Retriever bounds the read's cost on long takes: it votes on a voxel map of the bank for the K old keyframes to read.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .clip import H, PH, PW, W, load_cameras, read_depth, read_semantic

S = W // PW                                                              # render pixels per proxy pixel (2)
FX = 826.4 * W / 1344                                                    # CARLA camera intrinsics at 672x384
CX, CY = W / 2, H / 2
KEY = 12                                                                 # one keyframe every 0.5 s
SKY, VEHICLE, DYNAMIC = 1, 10, (8, 9)                                    # class ids; dynamic = human, animal
K_STATIC, K_OBJECT, K_SKY = 0, 1, 2                                      # kind of surface a pixel shows
SRC_DILATE, TGT_DILATE = 6, 2                                            # proxy pixels
DEPTH_TOL = (0.05, 0.15)                                                 # occlusion test: |d_src - z| < 5% z + 0.15 m
SKY_DIST = 1.0e5                                                         # where sky points are put (metres)
MIP = 3                                                                  # mip levels below full resolution
CHUNK = 32
CLOSER = 0.7                                                             # revisit: an old view saw it from < 0.7x as far
ADEQUATE = 1.25                                                          # colour source: within 1.25x the closest view
GATE = 0.15                                                              # a segment uses memory if >= 15% is a revisit
SKY_BIN = math.radians(10)


def basis(rot):
    """UE camera basis (forward, right, up) from pitch, yaw (degrees); roll is 0."""
    p, y = np.radians(rot[0]), np.radians(rot[1])
    f = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)])
    r = np.array([-np.sin(y), np.cos(y), 0.0])
    u = np.array([-np.sin(p) * np.cos(y), -np.sin(p) * np.sin(y), np.cos(p)])
    return f, r, u


def keys_until(last: int) -> list[int]:
    return list(range(0, last + 1, KEY)) if last >= 0 else []


class Geometry:
    """Proxy depth, surface kinds, masks and camera poses of frames 0 .. n-1 of a clip, on `device`."""

    def __init__(self, clip: Path, n: int, device, sub: str = "conditions_coarse"):
        d = np.stack([read_depth(clip, t, sub) for t in range(n)])
        s = np.stack([read_semantic(clip, t, sub) for t in range(n)])
        cams = load_cameras(clip, n)
        B = np.array([np.stack(basis(c["rot"])) for c in cams])
        self.n, self.device = n, device
        self.depth = torch.from_numpy(d.copy()).to(device)
        sem = torch.from_numpy(s).to(device)
        dyn = torch.zeros_like(sem, dtype=torch.bool)
        for c in DYNAMIC:
            dyn |= sem == c
        self.kind = torch.zeros_like(sem)
        self.kind[sem == VEHICLE] = K_OBJECT
        self.kind[sem == SKY] = K_SKY
        grow = lambda m, r: F.max_pool2d(m.float()[:, None], 2 * r + 1, stride=1, padding=r)[:, 0] > 0.5  # noqa: E731
        usable = ((self.depth > 1e-3) & (sem != SKY)) | (self.kind == K_SKY)
        self.static_src = usable & ~grow(dyn, SRC_DILATE)                # pixels a keyframe may give to memory
        self.static_tgt = usable & ~grow(dyn, TGT_DILATE)                # pixels of a target frame memory may fill
        self.loc = torch.tensor(np.array([c["loc"] for c in cams]), dtype=torch.float32, device=device)
        self.fwd, self.right, self.up = [torch.tensor(B[:, i], dtype=torch.float32, device=device) for i in range(3)]
        ys, xs = torch.meshgrid(torch.arange(H, device=device) + 0.5, torch.arange(W, device=device) + 0.5, indexing="ij")
        self._a, self._b = (xs - CX) / FX, -(ys - CY) / FX

    def usable(self, t: int) -> torch.Tensor:
        """Pixels of frame t memory may fill, at render size."""
        return self.static_tgt[t].repeat_interleave(S, 0).repeat_interleave(S, 1)

    def _target(self, t: int):
        """World point, distance, usable mask and surface kind of every pixel of frame t (sky: a point far away)."""
        up2 = lambda x: x.repeat_interleave(S, 0).repeat_interleave(S, 1)  # noqa: E731
        d2, ok2, kind2 = up2(self.depth[t]), up2(self.static_tgt[t]), up2(self.kind[t])
        d2 = torch.where(kind2 == K_SKY, torch.full_like(d2, SKY_DIST), d2)
        X = self.loc[t] + d2[..., None] * (self.fwd[t] + self._a[..., None] * self.right[t] + self._b[..., None] * self.up[t])
        return X, d2, ok2, kind2

    def _project(self, X, ok2, kind2, keys):
        """Chunks of (keyframes [K], sampling grid [K, H, W, 2], depth z in each key view [K, H, W], inf = not seen)."""
        sky = (kind2 == K_SKY)[None]
        for i in range(0, len(keys), CHUNK):
            k = torch.as_tensor(keys[i:i + CHUNK], device=self.device)
            rel = X[None] - self.loc[k][:, None, None, :]
            z = (rel * self.fwd[k][:, None, None, :]).sum(-1)
            u = CX + FX * (rel * self.right[k][:, None, None, :]).sum(-1) / z
            v = CY - FX * (rel * self.up[k][:, None, None, :]).sum(-1) / z
            grid = torch.stack((2 * u / W - 1, 2 * v / H - 1), -1).nan_to_num(-2.0)
            geo = torch.stack((self.depth[k], self.static_src[k].float(), self.kind[k].float()), 1)
            ds, sv, ks = F.grid_sample(geo, grid, mode="nearest", align_corners=False).unbind(1)
            ok = (ok2[None] & (z > 0.1) & (grid.abs().amax(-1) < 1) & (sv > 0.5) & (ks.round() == kind2[None])
                  & (sky | ((ds - z).abs() < DEPTH_TOL[0] * z + DEPTH_TOL[1])))
            z = torch.where(sky, torch.full_like(z, SKY_DIST), z)
            yield k, grid, torch.where(ok, z, torch.full_like(z, float("inf")))

    def _views(self, t: int, keys: list[int]):
        X, d2, ok2, kind2 = self._target(t)
        ks, grids, zs = zip(*self._project(X, ok2, kind2, keys))
        return torch.cat(ks), torch.cat(grids), torch.cat(zs), d2

    def _sample(self, rgb, src_t, grid, z, d2, mask):
        """Colour of every masked pixel from its source keyframe src_t [H, W]; read from a mip level of the keyframe when
        the source saw the surface from closer than the target does."""
        out = torch.zeros(3, H, W, device=self.device)
        lod = torch.log2((d2 / z).clamp(1, 2 ** MIP)).nan_to_num(0.0)
        lo = lod.floor().long().clamp(max=MIP)
        hi, w = (lo + 1).clamp(max=MIP), (lod - lo)[None]
        for key in torch.unique(src_t[mask]).tolist():
            level, cols = rgb[key][None].float(), []
            for i in range(MIP + 1):
                cols.append(F.grid_sample(level, grid[None], mode="bilinear", padding_mode="border", align_corners=False)[0])
                if i < MIP:
                    level = F.avg_pool2d(level, 2)
            cols = torch.stack(cols)
            a = cols.gather(0, lo[None, None].expand(1, 3, H, W))[0]
            b = cols.gather(0, hi[None, None].expand(1, 3, H, W))[0]
            out = torch.where((mask & (src_t == key))[None], a + (b - a) * w, out)
        return out

    def _pick(self, rgb, ks, grid, z, d2, sel, mask):
        src_t = torch.where(mask, ks[sel], torch.full_like(sel, -1))
        if rgb is None:
            return torch.zeros(3, H, W, device=self.device), mask, src_t
        g = grid.gather(0, sel[None, :, :, None].expand(1, H, W, 2))[0]
        return self._sample(rgb, src_t, g, z.gather(0, sel[None])[0], d2, mask), mask, src_t

    def _empty(self):
        z = torch.zeros(H, W, device=self.device)
        return torch.zeros(3, H, W, device=self.device), z > 1, torch.full((H, W), -1, dtype=torch.long, device=self.device)

    @torch.no_grad()
    def read(self, t: int, keys: list[int], rgb):
        """Everything the keyframes saw, closest view wins (the no-gate ablation). rgb: keyframe -> [3, H, W] uint8 on
        device. Returns colour [3, H, W] in 0..255, mask [H, W] and source keyframe [H, W]."""
        if not keys:
            return self._empty()
        ks, grid, z, d2 = self._views(t, keys)
        zc, sel = z.min(0)
        return self._pick(rgb, ks, grid, z, d2, sel, torch.isfinite(zc))

    @torch.no_grad()
    def closest(self, t: int, keys: list[int]):
        """Distance from which the keyframes saw each pixel of frame t at their closest [H, W]; inf = never seen."""
        best = torch.full((H, W), float("inf"), device=self.device)
        if keys:
            X, _, ok2, kind2 = self._target(t)
            for _, _, z in self._project(X, ok2, kind2, keys):
                best = torch.minimum(best, z.min(0).values)
        return best

    @torch.no_grad()
    def read_revisit(self, t: int, old: list[int], recent: list[int], rgb, prefer: str = "earliest"):
        """Memory for frame t on revisited surfaces only: seen in an `old` keyframe and either not seen in the `recent`
        ones or seen there only from much farther (z_old < CLOSER z_recent). The colour comes from an old keyframe that
        saw the surface at adequate resolution (no farther than the target, or within ADEQUATE of the closest old view):
        the earliest (the first rendering is kept) or the latest. Returns colour [3, H, W] 0..255, mask, source."""
        if not old:
            return self._empty()
        ks, grid, z, d2 = self._views(t, old)
        z_old = z.min(0).values
        mask = torch.isfinite(z_old) & (z_old < CLOSER * self.closest(t, recent))
        good = z <= torch.maximum(d2, ADEQUATE * z_old)[None]
        sel = good.float().argmax(0) if prefer == "earliest" else len(ks) - 1 - good.flip(0).float().argmax(0)
        return self._pick(rgb, ks, grid, z, d2, sel, mask)


# bounded retrieval: which K old keyframes the read uses
RET_FINE, RET_COARSE, RET_SPLIT = 1.0, 8.0, 24.0                         # metres: grids, and the distance between them


def _hash(c):                                                            # integer cells [P, 3] -> int64
    c = c + (1 << 20)
    return c[:, 0] | (c[:, 1] << 21) | (c[:, 2] << 42)


class Retriever:
    """Which K old keyframes to read for a segment, by voting on a voxel map of the bank, so that the read's cost stops
    growing with the take.

    Write (add, once per keyframe): its stored pixels are lifted to world points and filed by cell on a 1 m and an 8 m
    grid, keeping per (cell, keyframe) the closest distance it saw the cell from; sky pixels are filed by viewing
    direction (10 degree bins).
    Select (once per segment): the segment's usable pixels (every 2nd frame) are lifted the same way and looked up by
    cell (1 m grid within 24 m of the camera, 8 m beyond). Each cell votes, with its pixel count, for its predicted
    source (the earliest old keyframe that saw it from no farther than the read's adequacy threshold) and for its
    closest view. The K keyframes with the most votes are read, with every recent keyframe, by the exact read.
    """

    def __init__(self, geo: Geometry, k: int = 48):
        self.geo, self.k, dev = geo, k, geo.device
        ys, xs = torch.meshgrid(torch.arange(H // S, device=dev), torch.arange(W // S, device=dev), indexing="ij")
        self._a, self._b = (S * xs + S / 2 - CX) / FX, -(S * ys + S / 2 - CY) / FX
        self._tab = {g: ([], [], []) for g in ("fine", "coarse", "sky")}
        self._cat, self.keys = {}, set()

    def _lift(self, ts, mask):
        g, t = self.geo, torch.as_tensor(ts, device=self.geo.device)
        ray = (g.fwd[t][:, None, None] + self._a[None, ..., None] * g.right[t][:, None, None]
               + self._b[None, ..., None] * g.up[t][:, None, None])
        d, m, kind = g.depth[t], mask[t], g.kind[t]
        pt, sk = m & (kind != K_SKY), m & (kind == K_SKY)
        s = ray[sk]
        return (g.loc[t][:, None, None] + d[..., None] * ray)[pt], d[pt], s / s.norm(dim=-1, keepdim=True)

    @staticmethod
    def _sky_bin(s):
        na = round(2 * math.pi / SKY_BIN)
        az = torch.floor(torch.atan2(s[:, 1], s[:, 0]) / SKY_BIN).long() % na
        el = torch.floor(torch.asin(s[:, 2].clamp(-1, 1)) / SKY_BIN).long() + 16
        return az * 64 + el

    def add(self, keys):
        for key in [k for k in ([keys] if isinstance(keys, int) else keys) if k not in self.keys]:
            X, d, s = self._lift([key], self.geo.static_src)
            for g, size in (("fine", RET_FINE), ("coarse", RET_COARSE)):
                u, inv = torch.unique(_hash(torch.floor(X / size).long()), return_inverse=True)
                dm = torch.full((len(u),), float("inf"), device=X.device).scatter_reduce(0, inv, d, "amin")
                for lst, v in zip(self._tab[g], (u, torch.full_like(u, key), dm)):
                    lst.append(v)
            if len(s):
                u = torch.unique(self._sky_bin(s))
                for lst, v in zip(self._tab["sky"], (u, torch.full_like(u, key), torch.zeros(len(u), device=u.device))):
                    lst.append(v)
            self._cat.clear()
            self.keys.add(key)

    def _table(self, g):
        if g not in self._cat and self._tab[g][0]:
            self._cat[g] = tuple(torch.cat(x) for x in self._tab[g])
            self._tab[g] = tuple([x] for x in self._cat[g])
        return self._cat.get(g)

    def _entries(self, ts, last, step):
        X, d, s = self._lift(list(ts)[::step], self.geo.static_tgt)
        cs, ks, ds, ws, zs, ths, off = [], [], [], [], [], [], 0
        jobs = [("fine", _hash(torch.floor(X[d <= RET_SPLIT] / RET_FINE).long()), d[d <= RET_SPLIT]),
                ("coarse", _hash(torch.floor(X[d > RET_SPLIT] / RET_COARSE).long()), d[d > RET_SPLIT])]
        if len(s):
            jobs.append(("sky", self._sky_bin(s), torch.zeros(len(s), device=s.device)))
        for g, hh, dd in jobs:
            tab = self._table(g)
            if tab is None or not len(hh):
                continue
            h, inv, cnt = torch.unique(hh, return_inverse=True, return_counts=True)
            dt = torch.zeros(len(h), device=h.device).scatter_add(0, inv, dd) / cnt
            m = torch.isin(tab[0], h) & (tab[1] <= last)
            if not m.any():
                continue
            c = torch.searchsorted(h, tab[0][m])
            D = tab[2][m]
            zmin = torch.full((len(h),), float("inf"), device=h.device).scatter_reduce(0, c, D, "amin")
            cs.append(c + off); ks.append(tab[1][m]); ds.append(D); ws.append(cnt.float()); zs.append(zmin)
            ths.append(torch.maximum(dt, ADEQUATE * zmin) if g != "sky" else torch.full_like(zmin, float("inf")))
            off += len(h)
        if not cs:
            return None
        return tuple(torch.cat(x) for x in (cs, ks, ds, ws, zs, ths))

    def select(self, ts, old: list[int], step: int = 2) -> list[int]:
        """The old keyframes to read for target frames ts (all of them if there are no more than K)."""
        if len(old) <= self.k:
            return old
        e = self._entries(ts, max(old), step)
        if e is None:
            return []
        c, k, D, w, zmin, thr = e
        big = torch.full((len(w),), 1 << 40, device=c.device, dtype=k.dtype)
        good, close = D <= thr[c], D <= zmin[c]
        cand = torch.cat([big.scatter_reduce(0, c[good], k[good], "amin"), big.scatter_reduce(0, c[close], k[close], "amin")])
        ww = torch.cat([w, w])
        ok = cand < (1 << 40)
        u, inv = torch.unique(cand[ok], return_inverse=True)
        votes = torch.zeros(len(u), device=c.device).scatter_add(0, inv, ww[ok])
        top = u[torch.argsort(votes, descending=True)[:self.k]].tolist()
        oldset = set(old)
        return sorted(x for x in top if x in oldset)

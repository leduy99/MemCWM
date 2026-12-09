"""Clip folders: the proxy, cameras, captions and ground truth of one walk, and the DUV encoding of the proxy.

A clip folder holds
    conditions_coarse/NNNNNN.depth.f32        coarse proxy: metric depth, float32, 336x192 (what the renderer reads)
    conditions_coarse/NNNNNN.semantic_id.png  coarse proxy: class id 0..11, 8-bit, 336x192
    conditions/...                            the exact proxy, same format (optional: --mem-geometry fine)
    cameras.json                              {"frames": [{"loc": [x, y, z], "rot": [pitch, yaw, roll]}, ...]} (UE, metres)
    captions.json                             {"segments": [text, ...]}: one caption per 8-latent segment (64 frames)
    rgb.mp4                                   ground truth, 24 fps (its frame 0 is the first frame; optional with --anchor)

Frames past the end of the proxy hold the last frame (the sampler emits whole 64-frame segments; metrics stop at the
clip's last real frame).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

W, H, FPS = 672, 384, 24.0                     # render size (21 x 12 latent tokens per frame) and frame rate
PW, PH = 336, 192                              # proxy size
# DUV encoding of the proxy (as the released Code World Model, github.com/buaacyw/code-world-model, Apache-2.0):
# R = log depth between 0.3 and 256 m (near = 1), G/B = class code.
DEPTH_NEAR, DEPTH_FAR, DEPTH_EPS = 0.3, 256.0, 1.0e-3
SEMANTIC_U, SEMANTIC_V = (32, 96, 160, 224), (43, 128, 213)


def n_proxy_frames(clip: Path, sub: str = "conditions_coarse") -> int:
    return len(list((clip / sub).glob("*.depth.f32")))


def proxy_index(clip: Path, t: int, sub: str = "conditions_coarse") -> int:
    """Frame t of the proxy, holding the last frame past the end."""
    return min(t, n_proxy_frames(clip, sub) - 1)


def read_depth(clip: Path, t: int, sub: str = "conditions_coarse") -> np.ndarray:
    p = clip / sub / f"{proxy_index(clip, t, sub):06d}.depth.f32"
    return np.frombuffer(p.read_bytes(), dtype="<f4").reshape(PH, PW)


def read_semantic(clip: Path, t: int, sub: str = "conditions_coarse") -> np.ndarray:
    from PIL import Image
    with Image.open(clip / sub / f"{proxy_index(clip, t, sub):06d}.semantic_id.png") as im:
        return np.asarray(im, dtype=np.uint8).copy()


def duv_frame(depth: np.ndarray, semantic: np.ndarray) -> np.ndarray:
    """Depth (metres) + class ids -> DUV [PH, PW, 3] float32 in [0, 1]."""
    valid = depth > DEPTH_EPS
    code = np.zeros(depth.shape, dtype=np.uint16)
    if valid.any():
        d = np.clip(depth[valid].astype(np.float64), DEPTH_NEAR, DEPTH_FAR)
        x = (math.log(DEPTH_FAR) - np.log(d)) / (math.log(DEPTH_FAR) - math.log(DEPTH_NEAR))
        code[valid] = np.floor(np.clip(x, 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
    u = np.asarray(SEMANTIC_U, dtype=np.uint8)[semantic % 4]
    v = np.asarray(SEMANTIC_V, dtype=np.uint8)[semantic // 4]
    return np.stack((code.astype(np.float32) / 65535.0, u.astype(np.float32) / 255.0, v.astype(np.float32) / 255.0), -1)


def load_duv(clip: Path, n: int, sub: str = "conditions_coarse") -> torch.Tensor:
    """DUV of frames 0 .. n-1 at render size by pixel repetition: float16 [n, 3, H, W] in [0, 1]."""
    x = np.stack([duv_frame(read_depth(clip, t, sub), read_semantic(clip, t, sub)) for t in range(n)])
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    return x.repeat_interleave(H // PH, dim=2).repeat_interleave(W // PW, dim=3).to(torch.float16)


def load_cameras(clip: Path, n: int) -> list[dict]:
    """Poses of frames 0 .. n-1 (the last one held past the end)."""
    cams = json.loads((clip / "cameras.json").read_text())["frames"]
    return [cams[min(t, len(cams) - 1)] for t in range(n)]


def load_captions(clip: Path) -> list[str]:
    return json.loads((clip / "captions.json").read_text())["segments"]


def load_rgb(clip: Path, n: int | None = None, device="cpu") -> torch.Tensor:
    """Frames of rgb.mp4 resized to W x H (antialiased bilinear): uint8 [F, 3, H, W] on the CPU."""
    import av
    import torch.nn.functional as F
    out, buf = [], []

    def flush():
        x = torch.from_numpy(np.stack(buf)).to(device).permute(0, 3, 1, 2).float()
        y = F.interpolate(x, size=(H, W), mode="bilinear", antialias=True, align_corners=False)
        out.append(y.round().clamp(0, 255).to(torch.uint8).cpu())
        buf.clear()

    with av.open(str(clip / "rgb.mp4")) as c:
        for i, f in enumerate(c.decode(video=0)):
            if n is not None and i >= n:
                break
            buf.append(f.to_ndarray(format="rgb24"))
            if len(buf) == 64:
                flush()
    if buf:
        flush()
    return torch.cat(out)


def load_image(path: Path) -> torch.Tensor:
    """Any image -> float [3, H, W] in [0, 1] at render size."""
    from PIL import Image
    import torch.nn.functional as F
    img = torch.from_numpy(np.asarray(Image.open(path).convert("RGB"))).permute(2, 0, 1).float() / 255.0
    return F.interpolate(img[None], size=(H, W), mode="bilinear", antialias=True)[0]


def save_mp4(frames01: torch.Tensor, path: Path, fps: float = FPS):
    """[F, 3, H, W] in [0, 1] -> H.264 mp4 (CRF 18)."""
    import av
    arr = (frames01.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=int(fps))
        s.width, s.height, s.pix_fmt = arr.shape[2], arr.shape[1], "yuv420p"
        s.options = {"crf": "18", "movflags": "+faststart"}
        for f in arr:
            for p in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)

"""Render a long take with MemCWM: a causal four-step renderer on LTX-2.3 that reads its own memory through the proxy.

    python -m memcwm.take --clip CLIP_DIR --out OUT_DIR [--memory revisit|none] [--segments N] [--seed 42]
    python -m memcwm.take --clip CLIP_DIR --anchor first_frame.png --out OUT_DIR       # any first frame

Paths to the weights come from --checkpoint / --ltx / --gemma or the environment (MEMCWM_CHECKPOINT, LTX_CHECKPOINT,
GEMMA_DIR); see README.md. The clip folder format is in memcwm/clip.py.

The take is generated in segments of 8 latents (64 frames, 2.67 s). Segment g (latents c0 .. c0+7, c0 = 1 + 8g) is
generated in a window that holds
  history    the last 24 generated latents (three segments), each segment noised once to sigma 0.2 when finished;
             while the window still reaches the take start, the first frame (latent 0, clean) leads the window
  reference  the proxy of every latent in the window, encoded causally segment by segment; with memory, the proxy of
             a revisited surface carries the colour the take already gave it (memcwm/memory.py)
  current    the segment, sampled with the four-step x0 ladder (no guidance) the renderer was distilled for
Each block reads the caption of its own segment. Memory (--memory revisit, the paper's protocol): once per segment, the
frames rendered so far are decoded, keyframes every 0.5 s older than 4 s before the segment are read for its frames
(read_revisit), and the segment uses that memory when revisited surfaces cover >= 15% of its usable pixels.
Writes take.mp4, take_sbs.mp4 (reference | generated | ground truth) and take.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import clip as CL
from . import memory as M
from .model import C_, KV, N_, R_, TOK, block_allowed, encode_captions, install_kv_cache, load_renderer, load_vae, \
    patch_mask_prep, text_mask

FPL = 8                                                                  # frames per latent
SEG, HIST = 8, 24                                                        # latents per segment, history latents
HIST_NOISE, PROMPT_SIGMA = 0.2, 0.7
LADDER = (1.0, 0.909375, 0.725, 0.421875, 0.0)                           # the distilled student's four steps
RECENT = 96                                                              # frames that count as the recent past (4 s)


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", type=Path, required=True, help="clip folder (memcwm/clip.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", default=os.environ.get("MEMCWM_CHECKPOINT"), help="MemCWM renderer (safetensors)")
    ap.add_argument("--ltx", default=os.environ.get("LTX_CHECKPOINT"),
                    help="LTX-2.3 22B dev checkpoint (VAE and text connectors), ltx-2.3-22b-dev.safetensors")
    ap.add_argument("--gemma", default=os.environ.get("GEMMA_DIR"), help="Gemma 3 12B text encoder folder")
    ap.add_argument("--anchor", type=Path, default=None, help="first frame (default: frame 0 of the clip's rgb.mp4)")
    ap.add_argument("--memory", choices=["revisit", "none"], default="revisit")
    ap.add_argument("--mem-gate", choices=["revisit", "always"], default="revisit",
                    help="always: no revisit gate, every surface seen by keyframes at least 2 s old (ablation)")
    ap.add_argument("--mem-geometry", choices=["coarse", "fine"], default="coarse",
                    help="proxy the memory is read through: coarse (the renderer's input) or fine (exact depth, conditions/)")
    ap.add_argument("--mem-source", choices=["self", "gt"], default="self",
                    help="colours of the keyframes: the take's own frames, or ground truth (oracle ablation)")
    ap.add_argument("--retrieval", choices=["all", "topk"], default="all",
                    help="all: test every keyframe (the paper's tables); topk: the --mem-k voted by the voxel map "
                         "(constant cost on long takes)")
    ap.add_argument("--mem-k", type=int, default=48)
    ap.add_argument("--segments", type=int, default=0,
                    help="segments of 64 frames to render (0: enough to cover every proxy frame; the last one is held)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-sbs", action="store_true", help="skip take_sbs.mp4 (saves RAM on long takes)")
    a = ap.parse_args()
    for k in ("checkpoint", "ltx", "gemma"):
        if not getattr(a, k):
            ap.error(f"--{k} (or its environment variable) is required")
    if a.anchor is None and not (a.clip / "rgb.mp4").exists():
        ap.error("no rgb.mp4 in the clip: give the first frame with --anchor")
    if a.mem_source == "gt" and not (a.clip / "rgb.mp4").exists():
        ap.error("--mem-source gt needs the clip's rgb.mp4")
    return a


def window(c0: int):
    """Stream latents of the window for the segment starting at c0, whether it has the head (latent 0), its segment
    ranges [(a, e)] in window-local indices and the position index of every local latent."""
    w0 = max(1, c0 - HIST)
    head = w0 == 1
    lats = ([0] if head else []) + list(range(w0, c0 + SEG))
    pos_idx = [0] + [lat - w0 + 1 for lat in lats[1:]] if head else [lat - w0 + 1 for lat in lats]
    segs, s = [], 0
    for s0 in range(w0, c0 + SEG, SEG):
        e = s + SEG + (1 if head and s0 == w0 else 0)
        segs.append((s, e)); s = e
    return lats, head, segs, pos_idx


def main():  # noqa: PLR0915
    a = parse()
    from ltx_core.model.transformer.modality import Modality
    from ltx_trainer.model_loader import read_video_scale_factors
    from ltx_trainer.training_strategies.flexible import FlexibleStrategy, FlexibleStrategyConfig
    from ltx_trainer.validation_runner import _DEFAULT_TILING
    patch_mask_prep()
    dev = torch.device("cuda")
    a.out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    t0 = time.time()

    n_avail = CL.n_proxy_frames(a.clip)
    n_seg = a.segments or -(-(n_avail - 1) // (FPL * SEG))                # cover every proxy frame (last one held)
    n_lat = 1 + SEG * n_seg
    n_frames = 1 + FPL * (n_lat - 1)
    captions = CL.load_captions(a.clip)
    uniq = sorted(set(captions[:n_seg]), key=captions.index)
    ctx_of = dict(zip(uniq, encode_captions(uniq, a.ltx, a.gemma, dev)))           # before the 22B transformer
    seg_ctx = [ctx_of[captions[min(g, len(captions) - 1)]] for g in range(n_seg)]

    vae_path, enc, dec = load_vae(a.ltx, dev)
    tr = load_renderer(a.checkpoint, dev)
    install_kv_cache(tr)
    strat = FlexibleStrategy(FlexibleStrategyConfig(video=dict(is_generated=True, latents_dir="latents")))
    strat.video_scale_factors = read_video_scale_factors(vae_path)
    pos_full = strat._get_video_positions(1 + HIST + SEG, 12, 21, 1, CL.FPS, dev)

    def encode(frames01):                                                # [F, 3, H, W] 0..1 -> [128, L, 12, 21]
        x = (frames01.float() * 2 - 1).permute(1, 0, 2, 3)[None].to(dev, torch.bfloat16)
        with torch.inference_mode():
            return enc(x)[0].float()

    def decode(lat):                                                     # [128, L, 12, 21] -> [F, 3, H, W] 0..1 (CPU)
        with torch.inference_mode():
            v = torch.cat([c.float().cpu() for c in dec.tiled_decode(lat[None].to(torch.bfloat16),
                                                                     tiling_config=_DEFAULT_TILING)], dim=2)
        torch.cuda.empty_cache()
        return ((v + 1) / 2).clamp(0, 1)[0].permute(1, 0, 2, 3)

    tok = lambda z: z.permute(1, 2, 3, 0).reshape(1, -1, 128).float()   # noqa: E731
    duv = CL.load_duv(a.clip, n_frames).float()
    ref_frames = duv.clone()                                             # the reference video: proxy + memory
    mem = a.memory != "none"
    if mem:
        geo = M.Geometry(a.clip, n_frames, dev, sub="conditions" if a.mem_geometry == "fine" else "conditions_coarse")
        keys = M.keys_until(n_frames - 1)
        made = torch.zeros(n_frames, 3, CL.H, CL.W, dtype=torch.uint8)  # decoded frames (CPU)
        kf = {}                                                          # keyframe -> frame on the GPU
        decoded_to, dec_lat = -1, 0
        if a.mem_source == "gt":
            src = CL.load_rgb(a.clip, n_frames)
            src = torch.cat([src, src[-1:].expand(n_frames - src.shape[0], -1, -1, -1)]) if src.shape[0] < n_frames else src
            made, decoded_to = src, n_frames - 1
            kf = {x: src[x].to(dev) for x in keys}
        retr = M.Retriever(geo, k=a.mem_k) if a.retrieval == "topk" else None

    lat = torch.zeros(128, n_lat, 12, 21, device=dev)                    # generated stream; latent 0 = the first frame
    first = CL.load_image(a.anchor) if a.anchor else CL.load_rgb(a.clip, 1)[0].float() / 255.0
    lat[:, :1] = encode(first[None])
    head_ref = encode(duv[:1])
    ref_all = torch.zeros_like(lat)
    hnoisy, hlab = lat.clone(), torch.zeros(n_lat)                       # history as the model sees it, its timestep
    sig = torch.tensor(LADDER)
    psig = torch.full((1,), PROMPT_SIGMA, device=dev, dtype=torch.bfloat16)
    mem_share, seg_s = [], []

    def mtok(blocks, allowed, qi, ki):                                   # block mask -> [1, Tq, Tk] {0, 1} bf16
        sz = lambda ix: torch.tensor([(blocks[i][3] - blocks[i][2]) * TOK for i in ix])  # noqa: E731
        bq = torch.repeat_interleave(torch.tensor(qi), sz(qi)); bk = torch.repeat_interleave(torch.tensor(ki), sz(ki))
        return allowed[bq[:, None], bk[None, :]].to(dev, torch.bfloat16)[None]

    for g in range(n_seg):
        ts = time.time()
        c0 = 1 + SEG * g
        s0 = FPL * (c0 - 1)                                              # last frame before the segment
        seg_frames = range(s0 + 1, s0 + FPL * SEG + 1)
        if mem:
            if decoded_to < s0 - RECENT and g > 0:                       # decode the new latents (4 of causal context)
                lo = max(0, dec_lat - 1 - 4)
                fr = decode(lat[:, lo:c0])
                keep = 0 if dec_lat == 0 else FPL * (dec_lat - 1) + 1 - FPL * lo
                made[FPL * lo + keep:FPL * lo + fr.shape[0]] = (fr[keep:] * 255).round().to(torch.uint8)
                for x in keys:
                    if FPL * lo + keep <= x < FPL * lo + fr.shape[0]:
                        kf[x] = made[x].to(dev)
                decoded_to, dec_lat = FPL * lo + fr.shape[0] - 1, c0
                del fr
            old = [x for x in keys if x <= min(s0 - RECENT, decoded_to)]
            recent = [x for x in keys if s0 - RECENT < x <= s0]
            old_always = [x for x in keys if x <= min(s0 - 48, decoded_to)]
            pick = lambda ks: ks                                         # noqa: E731
            if retr is not None:
                pool = old_always if a.mem_gate == "always" else old
                retr.add(pool)
                cand = set(retr.select(seg_frames, pool))
                pick = lambda ks: [x for x in ks if x in cand]           # noqa: E731
            share = 0.0
            if a.mem_gate == "always" and old_always:
                shs = []
                for t in seg_frames:
                    c, m, _ = geo.read(t, pick(old_always), kf)
                    ref_frames[t] = torch.where(m[None].cpu(), (c / 255.0).cpu(), ref_frames[t])
                    shs.append(float(m.sum()) / max(1.0, float(geo.usable(t).sum())))
                share = float(np.mean(shs))
            elif a.mem_gate == "revisit" and old:
                cols, masks, shs = [], [], []
                for t in seg_frames:
                    c, m, _ = geo.read_revisit(t, pick(old), recent, kf, prefer="earliest")
                    cols.append(c / 255.0); masks.append(m)
                    shs.append(float(m.sum()) / max(1.0, float(geo.usable(t).sum())))
                share = float(np.mean(shs))
                if share >= M.GATE:                                      # the revisit gate
                    for i, t in enumerate(seg_frames):
                        ref_frames[t] = torch.where(masks[i][None].cpu(), cols[i].cpu(), ref_frames[t])
            mem_share.append(share)

        lats, head, segs, pidx = window(c0)
        w0 = lats[1] if head else lats[0]
        k0 = max(0, c0 - 1 - 12)                                         # reference: causal encoding, 12 latents warm-up
        ref_all[:, c0:c0 + SEG] = encode(ref_frames[FPL * k0:FPL * (c0 + SEG - 1) + 1])[:, c0 - k0:]
        torch.cuda.empty_cache()
        ref_lat = ref_all[:, w0:c0 + SEG]
        if head:
            ref_lat = torch.cat([head_ref, ref_lat], 1)
        rt, ht = tok(ref_lat), tok(hnoisy[:, lats])
        hl = hlab[lats].repeat_interleave(TOK).to(dev)
        pos = pos_full[:, :, torch.tensor([p * TOK + i for p in pidx for i in range(TOK)], device=dev)]
        n = len(segs)
        blocks = [(R_, k, s, e) for k, (s, e) in enumerate(segs)] + [(C_, k, s, e) for k, (s, e) in enumerate(segs[:-1])] \
            + [(N_, n - 1, *segs[-1])]
        allowed = block_allowed(blocks)
        rec_i, cur_i = list(range(len(blocks) - 1)), [len(blocks) - 1]
        sl = lambda b: slice(b[2] * TOK, b[3] * TOK)                     # noqa: E731
        rec_x = torch.cat([rt[:, sl(b)] if b[0] == R_ else ht[:, sl(b)] for b in blocks[:-1]], 1)
        rec_t = torch.cat([torch.zeros(sl(b).stop - sl(b).start, device=dev) if b[0] == R_ else hl[sl(b)]
                           for b in blocks[:-1]])
        rec_p = torch.cat([pos[:, :, sl(b)] for b in blocks[:-1]], 2)
        cur = sl(blocks[-1])
        cur_p = pos[:, :, cur]
        cur_head = torch.zeros(cur.stop - cur.start, dtype=torch.bool, device=dev)
        if head and n == 1:
            cur_head[:TOK] = True                                        # the first frame inside the first segment: clean
        head_x = ht[:, :TOK]
        m_rec, m_cur = mtok(blocks, allowed, rec_i, rec_i), mtok(blocks, allowed, cur_i, rec_i + cur_i)
        ctx, cmask = seg_ctx[g]
        ids = [min((w0 + SEG * k - 1) // SEG, n_seg - 1) for k in range(n)]   # each block reads its own segment's caption
        rctx = torch.cat([seg_ctx[i][0] for i in ids], 1)
        rcmask = text_mask(blocks[:-1], torch.stack([seg_ctx[i][1].reshape(-1) for i in ids]))

        def fwd(x, t, p, c, cm, mask):
            m = Modality(enabled=True, latent=x.to(torch.bfloat16), sigma=psig, timesteps=t[None].to(torch.bfloat16),
                         positions=p, context=c, context_mask=cm, attention_mask=mask)
            with torch.inference_mode():
                return tr(video=m, audio=None, perturbations=None)[0].float()

        KV.store, KV.mode = {}, "record"                                 # reference + history K/V, once per segment
        fwd(rec_x, rec_t, rec_p, rctx, rcmask, m_rec)
        KV.mode = "use"
        x = torch.randn(1, cur.stop - cur.start, 128, generator=gen, device=dev)
        if cur_head.any():
            x[:, :TOK] = head_x
        for i in range(len(sig) - 1):                                    # x0 ladder: predict x0, re-noise to the next sigma
            s, s_next = float(sig[i]), float(sig[i + 1])
            v = fwd(x, torch.where(cur_head, 0.0, s), cur_p, ctx, cmask, m_cur)
            x0 = x - s * v
            x = x0 if s_next == 0 else (1 - s_next) * x0 + s_next * torch.randn(x0.shape, generator=gen, device=dev)
            if cur_head.any():
                x[:, :TOK] = head_x
        KV.mode, KV.store = None, {}
        gx = x[:, TOK:] if cur_head.any() else x
        lat[:, c0:c0 + SEG] = gx.reshape(1, SEG, 12, 21, 128)[0].permute(3, 0, 1, 2)
        hx = (1 - HIST_NOISE) * gx + HIST_NOISE * torch.randn(gx.shape, generator=gen, device=dev)
        hnoisy[:, c0:c0 + SEG] = hx.reshape(1, SEG, 12, 21, 128)[0].permute(3, 0, 1, 2)
        hlab[c0:c0 + SEG] = HIST_NOISE
        seg_s.append(time.time() - ts)
        print(f"segment {g + 1}/{n_seg}  memory share {mem_share[-1] if mem_share else 0:.2f}  {seg_s[-1]:.1f}s", flush=True)

    video = decode(lat)
    CL.save_mp4(video, a.out / "take.mp4")
    if not a.no_sbs:
        side = [ref_frames[:video.shape[0]], video]
        if (a.clip / "rgb.mp4").exists():
            side.append(CL.load_rgb(a.clip, video.shape[0]).float() / 255.0)
        n_side = min(x.shape[0] for x in side)
        CL.save_mp4(torch.cat([x[:n_side] for x in side], dim=3), a.out / "take_sbs.mp4")
    (a.out / "take.json").write_text(json.dumps(dict(
        clip=str(a.clip), checkpoint=a.checkpoint, anchor=str(a.anchor) if a.anchor else None, frames=int(video.shape[0]),
        segments=n_seg, seed=a.seed, memory=a.memory, mem_gate=a.mem_gate, mem_geometry=a.mem_geometry,
        mem_source=a.mem_source, retrieval=a.retrieval, mem_k=a.mem_k, memory_share=mem_share, seconds_per_segment=seg_s,
        seconds=time.time() - t0, peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30), indent=1))
    print("done", a.out, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

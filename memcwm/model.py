"""The LTX-2.3 pieces the renderer uses (via Lightricks' ltx-core / ltx-trainer), and the causal segment attention.

Window layout of one step (one 8-latent segment = 64 frames is generated at a time):
  reference blocks  the proxy latents (with memory composited in) of every segment in the window; clean, timestep 0
  history blocks    earlier generated segments, each noised once to sigma 0.2 when it was finished (timestep 0.2)
  current block     the segment being generated
Attention follows training: a reference block sees reference blocks up to its own segment; a history block sees history
and reference up to its own segment; the current block sees all history, the reference up to itself and itself. The
reference and history never attend to the current block, so their keys and values are computed once per segment and
cached (KV); every denoising step then runs only the current block's tokens.
"""
from __future__ import annotations

import re

import torch

TOK = 12 * 21                                                            # tokens per latent frame at 672x384
R_, N_, C_ = 0, 1, 2                                                     # block kinds: reference, noisy (current), history


def block_allowed(blocks) -> torch.Tensor:
    """[nb, nb] bool: may block i attend to block j. blocks: (kind, segment, start, end)."""
    nb = len(blocks)
    allowed = torch.zeros(nb, nb, dtype=torch.bool)
    for i, (qk, qs, _, _) in enumerate(blocks):
        for j, (kk, ks, _, _) in enumerate(blocks):
            if qk == R_:
                ok = kk == R_ and ks <= qs
            elif qk == C_:
                ok = kk in (R_, C_) and ks <= qs
            else:
                ok = (kk == R_ and ks <= qs) or (kk == C_ and ks < qs) or (kk == N_ and ks == qs)
            allowed[i, j] = ok
    return allowed


def text_mask(blocks, cap_valid: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """[1, 1, T, N*1024] additive cross-attention mask: the tokens of segment k's blocks read only caption k."""
    dev = cap_valid.device
    seg = torch.repeat_interleave(torch.tensor([s for _, s, _, _ in blocks], device=dev),
                                  torch.tensor([(e - a) * TOK for _, _, a, e in blocks], device=dev))
    n = cap_valid.shape[0]
    col_seg = torch.arange(n, device=dev).repeat_interleave(cap_valid.shape[1])
    ok = (seg[:, None] == col_seg[None, :]) & cap_valid.reshape(-1).bool()[None, :]
    return torch.where(ok, 0.0, -torch.finfo(dtype).max).to(dtype)[None, None]


def patch_mask_prep():
    """LTX turns a [0, 1] self-attention mask into a log-space bias with a boolean index_put (several GB at 20k tokens);
    for a {0, 1} mask the same bias is a where()."""
    from ltx_core.model.transformer import transformer_args as TA

    def prep(self, attention_mask, x_dtype):
        if attention_mask is None:
            return None
        return torch.where(attention_mask > 0, 0.0, torch.finfo(x_dtype).min).to(x_dtype).unsqueeze(1)

    for name in dir(TA):
        cls = getattr(TA, name)
        if isinstance(cls, type) and "_prepare_self_attention_mask" in cls.__dict__:
            cls._prepare_self_attention_mask = prep


class KV:
    """Self-attention K/V cache used by the patched Attention.forward (install_kv_cache)."""
    mode = None                                                          # None | "record" | "use"
    store: dict = {}                                                     # layer -> (k, v)


def install_kv_cache(transformer):
    """Patch LTX's Attention so that self-attention can record the K/V of the reference + history blocks and later
    prepend them to the current block's own K/V."""
    from ltx_core.model.transformer.attention import Attention
    found = 0
    for name, mod in transformer.named_modules():
        m = re.search(r"transformer_blocks\.(\d+)\.attn1$", name)
        if m and isinstance(mod, Attention):
            mod._memcwm_layer = int(m.group(1)); found += 1
    assert found, "no transformer_blocks.*.attn1 found"
    if getattr(Attention, "_memcwm_patched", False):
        return
    Attention._memcwm_patched = True
    orig = Attention.forward

    def forward(self, x, context=None, mask=None, pe=None, k_pe=None, perturbation_mask=None, all_perturbed=False):
        layer = getattr(self, "_memcwm_layer", None)
        if KV.mode is None or context is not None or layer is None or all_perturbed:
            return orig(self, x, context, mask, pe, k_pe, perturbation_mask, all_perturbed)
        v = self.to_v(x)
        q, k = self.preattention_function(self.to_q(x), self.to_k(x), self, mask, pe, k_pe)
        if KV.mode == "record":
            KV.store[layer] = (k, v)
        else:
            kc, vc = KV.store[layer]
            k, v = torch.cat([kc, k], 1), torch.cat([vc, v], 1)
        out = self.masked_attention_function(q, k, v, self.heads, mask)
        if self.to_gate_logits is not None:
            out = self.gated_attention_function(x, out, self)
        return self.to_out(out)

    Attention.forward = forward


def load_renderer(checkpoint: str, device):
    """The MemCWM renderer: a full LTX-2.3 transformer checkpoint (single safetensors file)."""
    from ltx_trainer.model_loader import load_transformer
    return load_transformer(str(checkpoint), device=device, dtype=torch.bfloat16).eval()


def load_vae(ltx_checkpoint: str, device):
    from ltx_trainer.model_loader import load_video_vae_decoder, load_video_vae_encoder, resolve_video_vae_path
    path = resolve_video_vae_path(ltx_checkpoint)
    enc = load_video_vae_encoder(path, device=device, dtype=torch.bfloat16).eval()
    dec = load_video_vae_decoder(path, device=device, dtype=torch.bfloat16).eval()
    return path, enc, dec


@torch.inference_mode()
def encode_captions(texts: list[str], ltx_checkpoint: str, gemma: str, device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Captions -> (context [1, 1024, D], additive mask) as the renderer reads them: Gemma 3 hidden states, LTX-2.3's
    feature extractor and connectors. The text encoder is loaded and freed here, before the transformer."""
    from ltx_core.text_encoders.gemma import convert_to_additive_mask
    from ltx_trainer.model_loader import embedding_weight_paths, load_embeddings_processor, load_text_encoder
    te = load_text_encoder(gemma, device=device, dtype=torch.bfloat16)
    ep = load_embeddings_processor(embedding_weight_paths(ltx_checkpoint, gemma), gemma_model_path=gemma, device=device,
                                   dtype=torch.bfloat16)
    out = []
    for text in texts:
        hs, mask = te.encode([text])[0]
        v, au = ep.feature_extractor(hs, mask, "left")
        ctx, _, cm = ep.create_embeddings(v, au, convert_to_additive_mask(mask, v.dtype))
        out.append((ctx, cm))
    del te, ep
    torch.cuda.empty_cache()
    return out

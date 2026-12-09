# Notices

## LTX-2.x

MemCWM is built on LTX-2.3 by Lightricks. The renderer weights are fine-tuned and distilled from LTX-2.3, and the code
runs Lightricks' `ltx-core` and `ltx-trainer` packages (installed from github.com/Lightricks/LTX-2 at commit
`400fd31054597515f47125691032c04b1c3ee24e`; not copied into this repository). The weights and this repository are
Derivatives of LTX-2.x and are distributed under the **LTX-2.x Community License Agreement** (`LICENSE`), including the
use-based restrictions of its Section 4 and Attachment A, which apply to every user and every further distribution.
Commercial use by entities with annual revenues of USD 10,000,000 or more requires a commercial license from Lightricks.

Modified behaviour of LTX-2.x code (Section 3.3): `memcwm/model.py` changes, at run time, how LTX-2.x computes
self-attention and its masks:

- `install_kv_cache` replaces `ltx_core.model.transformer.attention.Attention.forward` so that self-attention can record
  and reuse the keys and values of the reference and history tokens (output unchanged up to numerical precision);
- `patch_mask_prep` replaces `_prepare_self_attention_mask` of the transformer argument classes with an equivalent
  `torch.where` (same bias for {0, 1} masks, less memory).

No file of the LTX-2 repository is modified.

## Other components

- The DUV encoding of the proxy (`memcwm/clip.py`) follows Code World Model (github.com/buaacyw/code-world-model),
  Apache License 2.0.
- LPIPS (github.com/richzhang/PerceptualSimilarity), BSD 2-Clause, is used by the benchmark scripts.
- The text encoder, Gemma 3 12B, is downloaded by the user under the Gemma Terms of Use.

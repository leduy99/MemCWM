# MemCWM: Memory for Revisits in Code World Models

**Paper:** https://arxiv.org/abs/2612.06486 · **Project page:** https://leduy99.github.io/MemCWM

MemCWM gives a code world model a memory of what it has already rendered. A code world model keeps the world as code
and renders it with a video model through a proxy of depth and semantic classes, so it already knows the depth of
every pixel and where the camera is. MemCWM uses that to lift each pixel of the frame being rendered, project it into
frames the renderer drew earlier, and keep the colour wherever the same surface was seen. The memory is written into
the reference channel the renderer already reads: no added attention tokens, no trainable module, no per-scene
optimization. When the camera returns to a place, it looks the way it did on the first visit, even minutes later.

This repository contains inference (the causal four-step renderer on LTX-2.3 with its memory) and the benchmark
(the frozen revisit pairs of the paper's three sets and the scoring scripts).

```
memcwm/clip.py      clip folders: proxy, cameras, captions, ground truth; DUV encoding of the proxy
memcwm/memory.py    proxy-anchored appearance memory: Geometry (read, read_revisit), Retriever (bounded retrieval)
memcwm/model.py     LTX-2.3 loading, causal segment attention, K/V cache, caption encoding
memcwm/take.py      render a long take (python -m memcwm.take)
bench/              revisit_pairs.py, revisit_eval.py, fidelity_eval.py, absence_split.py; data/*_pairs.json
scripts/            render_benchmark.sh, score_benchmark.sh
```

## Install

Python 3.10-3.12, a CUDA GPU with 80 GB (one A100 or H100).

```bash
git clone https://github.com/leduy99/MemCWM && cd MemCWM
pip install -e ".[bench]"        # installs Lightricks' ltx-core and ltx-trainer at the commit used in the paper
```

## Weights

| what | where | environment variable |
|---|---|---|
| MemCWM renderer (4 steps, 672x384) | [leduy99/MemCWM](https://huggingface.co/leduy99/MemCWM), `memcwm-22b-4step.safetensors` | `MEMCWM_CHECKPOINT` |
| LTX-2.3 22B dev (VAE, text connectors) | [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3), `ltx-2.3-22b-dev.safetensors` | `LTX_CHECKPOINT` |
| Gemma 3 12B text encoder | [google/gemma-3-12b-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized) (gated) | `GEMMA_DIR` |

```bash
huggingface-cli download leduy99/MemCWM memcwm-22b-4step.safetensors --local-dir weights
export MEMCWM_CHECKPOINT=weights/memcwm-22b-4step.safetensors
export LTX_CHECKPOINT=/path/to/ltx-2.3-22b-dev.safetensors
export GEMMA_DIR=/path/to/gemma-3-12b-it-qat-q4_0-unquantized
```

## Clip format

A clip is a folder:

```
conditions_coarse/000000.depth.f32         coarse proxy: metric depth, float32, 336x192 (the renderer's input)
conditions_coarse/000000.semantic_id.png   coarse proxy: class id 0..11, 8-bit, 336x192
conditions/...                             exact proxy, same format (optional; benchmark scoring and --mem-geometry fine)
cameras.json                               {"frames": [{"loc": [x, y, z], "rot": [pitch, yaw, roll]}, ...]}  (UE axes, metres, degrees)
captions.json                              {"segments": ["caption of frames 1-64", "caption of frames 65-128", ...]}
rgb.mp4                                    ground truth at 24 fps (frame 0 is the first frame; or give --anchor)
```

Class ids, depth encoding and camera conventions follow the CARLA export of Code World Model; see `memcwm/clip.py`
and `memcwm/memory.py`.

## Render a take

```bash
python -m memcwm.take --clip path/to/clip --out out/clip                  # memory on (the paper's protocol)
python -m memcwm.take --clip path/to/clip --out out/clip_nomem --memory none
python -m memcwm.take --clip path/to/clip --anchor my_first_frame.png --out out/clip_styled
```

The take is generated 64 frames (2.67 s) at a time, with three earlier segments as history and the proxy of every
frame as reference. Before each segment, keyframes older than 4 s are read for its frames; the segment shows memory on
surfaces it can no longer see in its recent past when they cover at least 15% of the picture. Output: `take.mp4`,
`take_sbs.mp4` (reference with memory | generated | ground truth) and `take.json` (memory share per segment, timing).

Options: `--retrieval topk --mem-k 48` reads only the 48 old keyframes voted by a voxel map (constant cost on long
takes; the paper's tables use `all`), `--mem-gate always` (no revisit gate), `--mem-geometry fine` (memory read through
exact depth), `--mem-source gt` (ground-truth colours in memory, an oracle), `--segments N`, `--seed`.

## Benchmark

`bench/data/` holds the frozen return pairs of the three sets, computed from ground-truth geometry before any model ran
(`bench/revisit_pairs.py`):

| set | clips | length | return pairs |
|---|---|---|---|
| CARLA-Revisit (`carla_revisit`) | 48 | 39 s | 365 |
| Loop (`loop`) | 18 | 165 s | 978 |
| Unreal Engine (`unreal`) | 21 | 39 s | 166 |

The clips themselves (proxy, cameras, captions, ground truth): [TODO: dataset link].

```bash
bash scripts/render_benchmark.sh DATA/carla_revisit bench/data/carla_revisit_clips.txt runs/carla_revisit
bash scripts/score_benchmark.sh carla_revisit DATA/carla_revisit runs/carla_revisit
```

`revisit_eval.py` scores any model listed in a `models.json` (a row per model: a video path pattern with `{clip}`,
its fps, and the rows/columns of the ground-truth frame it covers), always on the frames every listed model covers.

Results of the released renderer in the paper (consistency LPIPS to its own first visit, lower is better):

| set | no memory | MemCWM |
|---|---|---|
| CARLA-Revisit | .542 | .474 |
| Loop | .634 | .521 |

## License

The renderer weights are fine-tuned and distilled from LTX-2.3, and this code runs Lightricks' LTX-2 packages; both
are distributed under the [LTX-2.x Community License Agreement](LICENSE), including its use restrictions. See
[NOTICE.md](NOTICE.md) for what is modified and for the other components.

## Citation

```bibtex
@article{memcwm2026,
  title  = {MemCWM: Memory for Revisits in Code World Models},
  author = {Duy Le Dinh Anh and Tingting Liao and Dequan Yang and Xuezhi Liang and Guangyi Liu},
  journal = {arXiv preprint arXiv:2612.06486},
  year   = {2026}
}
```

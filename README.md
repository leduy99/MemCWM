<div align="center">

<h2>MemCWM: Memory for Revisits in Code World Models</h2>

<p>
  <a href="https://github.com/leduy99"><b>Duy Le Dinh Anh</b></a> &nbsp;·&nbsp;
  <a href="https://tingtingliao.github.io/"><b>Tingting Liao</b></a> &nbsp;·&nbsp;
  <b>Dequan Yang</b> &nbsp;·&nbsp;
  <b>Xuezhi Liang</b> &nbsp;·&nbsp;
  <a href="https://guangyiliu.com/"><b>Guangyi Liu</b></a>
  <br>
  <sub>Institute of Foundation Models (IFM), MBZUAI</sub>
</p>

<div align="center">
  <a href='https://arxiv.org/abs/2612.06486'><img src='https://img.shields.io/badge/arXiv-2612.06486-red?logo=arxiv&logoColor=darkred&labelColor=white'></a> &ensp;
  <a href='https://leduy99.github.io/MemCWM'><img src='https://img.shields.io/badge/project-page-green?logo=googlechrome&logoColor=green&labelColor=white'></a> &ensp;
  <a href='https://huggingface.co/leduy99/MemCWM'><img src='https://img.shields.io/badge/HuggingFace-model-yellow?logo=huggingface&logoColor=yellow&labelColor=white'></a> &ensp;
  <a href='LICENSE'><img src='https://img.shields.io/badge/license-LTX--2_Community-blue?labelColor=white'></a>
</div>

<br>

<img src="assets/teaser.png" width="100%">

<sub>Walk away and come back about 30 s later. With MemCWM (green boxes) the street looks the way it did on the
first visit; renderers without this memory (red boxes) make up a new one.</sub>

</div>

---

A code world model keeps the world as code and renders it with a video model through a proxy of depth and semantic
classes. So it always knows **where** every surface is, but the video model forgets **what it looked like**: walk
around the block, and the planter you passed comes back as a different one.

MemCWM fixes this with the geometry the world model already has. For every frame it lifts the pixels with the proxy
depth, projects them into frames it rendered earlier, and copies the colour wherever the same surface was seen. That
memory goes into the reference channel the renderer already reads.

## ✨ Highlights

- **No new parameters**: no memory tokens, no trainable module, no per-scene optimisation. The memory is pure
  geometry on top of the renderer.
- **Remembers for minutes**: revisits stay consistent on 165 s loops, far beyond the 8 s of history the renderer sees.
- **Bounded cost**: `--retrieval topk` reads a fixed number of old keyframes, so long takes don't slow down.
- **Fast**: a causal LTX-2.3 renderer distilled to 4 steps renders a 40 s take in about 13 min on one 80 GB GPU.

## 📢 News

- **2026-12-09**: Released the inference code, the benchmark pairs and the renderer weights
  ([`leduy99/MemCWM`](https://huggingface.co/leduy99/MemCWM)).

## 🔧 Installation

```bash
git clone https://github.com/leduy99/MemCWM.git && cd MemCWM
conda create -n memcwm python=3.11 -y && conda activate memcwm
pip install -e ".[bench]"        # pulls Lightricks' ltx-core / ltx-trainer at the commit used in the paper
```

> Needs one 80 GB GPU (A100 / H100; about 58 GB peak) and Python 3.10–3.12.

Three sets of weights:

| what | where | env variable |
|:---|:---|:---|
| MemCWM renderer (4 steps, 672×384) | [`leduy99/MemCWM`](https://huggingface.co/leduy99/MemCWM) · `memcwm-22b-4step.safetensors` | `MEMCWM_CHECKPOINT` |
| LTX-2.3 22B dev (VAE, text connectors) | [`Lightricks/LTX-2.3`](https://huggingface.co/Lightricks/LTX-2.3) · `ltx-2.3-22b-dev.safetensors` | `LTX_CHECKPOINT` |
| Gemma 3 12B text encoder (gated) | [`google/gemma-3-12b-it-qat-q4_0-unquantized`](https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized) | `GEMMA_DIR` |

```bash
huggingface-cli download leduy99/MemCWM memcwm-22b-4step.safetensors --local-dir weights
export MEMCWM_CHECKPOINT=weights/memcwm-22b-4step.safetensors
export LTX_CHECKPOINT=/path/to/ltx-2.3-22b-dev.safetensors
export GEMMA_DIR=/path/to/gemma-3-12b-it-qat-q4_0-unquantized
```

## 🚀 Quick Start

Give it a proxy walk and a first frame, and it renders a long video that stays consistent on revisits.

```bash
# memory on (the paper's setting)
python -m memcwm.take --clip path/to/clip --out out/clip

# the same walk without memory, to see the difference
python -m memcwm.take --clip path/to/clip --out out/clip_nomem --memory none

# start from your own first frame
python -m memcwm.take --clip path/to/clip --anchor my_first_frame.png --out out/clip_mine
```

You get `take.mp4`, a side-by-side `take_sbs.mp4` (reference with memory | generated | ground truth) and `take.json`
(how much of each segment came from memory, timing).

<details>
<summary><b>Clip format</b>: what goes in a clip folder</summary>

<br>

```
conditions_coarse/000000.depth.f32         coarse proxy: metric depth, float32, 336x192 (the renderer's input)
conditions_coarse/000000.semantic_id.png   coarse proxy: class id 0..11, 8-bit, 336x192
conditions/...                             exact proxy, same format (optional; benchmark scoring and --mem-geometry fine)
cameras.json                               {"frames": [{"loc": [x, y, z], "rot": [pitch, yaw, roll]}, ...]}  (UE axes, metres, degrees)
captions.json                              {"segments": ["caption of frames 1-64", "caption of frames 65-128", ...]}
rgb.mp4                                    ground truth at 24 fps (frame 0 is the first frame; or give --anchor)
```

Class ids, depth encoding and camera conventions follow the CARLA export of
[Code World Model](https://github.com/buaacyw/code-world-model); see [`memcwm/clip.py`](memcwm/clip.py).

</details>

<details>
<summary><b>Options</b></summary>

<br>

| flag | what it does |
|:---|:---|
| `--memory revisit` / `none` | memory on (default) or off |
| `--retrieval all` / `topk`, `--mem-k 48` | read every old keyframe (the paper's tables) or only the 48 a voxel map votes for (constant cost) |
| `--mem-gate revisit` / `always` | use memory only on real revisits (default) or on every segment |
| `--mem-geometry coarse` / `fine` | read memory through the coarse proxy (default) or exact depth |
| `--mem-source self` / `gt` | remember the model's own frames (default) or ground truth (an oracle) |
| `--segments N`, `--seed S` | length (default: the whole proxy) and seed (default 42) |

</details>

## 🧠 How it works

<img src="assets/overview.png" width="100%">

- **Causal renderer.** LTX-2.3 renders 64 frames (2.7 s) at a time from the proxy, a caption, the first frame and
  the last three segments as short-term history. DMD distils it to 4 steps.
- **Memory bank.** Every 0.5 s a rendered frame is stored with its depth and camera.
- **Read.** For each new frame, find the stored views that saw the same surfaces, unproject with the proxy depth,
  reproject into them, and keep the colours that pass a depth test.
- **Revisit gate.** Memory enters the reference only when it shows surfaces the recent past no longer sees (at least
  15% of the picture), so ordinary forward walking is left alone.

## 📊 Benchmark

Three sets of frozen **return pairs** (a first visit and a later revisit of the same place), fixed from ground-truth
geometry before any model ran ([`bench/revisit_pairs.py`](bench/revisit_pairs.py)):

| set | clips | length | return pairs |
|:---|:---:|:---:|:---:|
| CARLA-Revisit | 48 | 39 s | 365 |
| Loop | 18 | 165 s | 978 |
| Unreal Engine | 21 | 39 s | 166 |

Consistency LPIPS between a revisit and its own first visit (lower is better), released renderer:

| set | no memory | **MemCWM** |
|:---|:---:|:---:|
| CARLA-Revisit | .542 | **.474** |
| Loop | .634 | **.521** |

```bash
bash scripts/render_benchmark.sh DATA/carla_revisit bench/data/carla_revisit_clips.txt runs/carla_revisit
bash scripts/score_benchmark.sh carla_revisit DATA/carla_revisit runs/carla_revisit
```

The pair lists are in [`bench/data/`](bench/data/); the clips themselves (proxy, cameras, captions, ground truth) will
follow. `revisit_eval.py` scores any model listed in a `models.json`, always on the frames every listed model covers.

<details>
<summary><b>Repository layout</b></summary>

<br>

```
memcwm/clip.py      clip folders: proxy, cameras, captions, ground truth; DUV encoding of the proxy
memcwm/memory.py    proxy-anchored appearance memory: Geometry (read, read_revisit), Retriever (bounded retrieval)
memcwm/model.py     LTX-2.3 loading, causal segment attention, K/V cache, caption encoding
memcwm/take.py      render a long take (python -m memcwm.take)
bench/              revisit_pairs.py, revisit_eval.py, fidelity_eval.py, absence_split.py; data/*_pairs.json
scripts/            render_benchmark.sh, score_benchmark.sh
```

</details>

## 📜 License

The renderer is fine-tuned and distilled from LTX-2.3, and this code runs Lightricks' LTX-2 packages, so both are
distributed under the [LTX-2.x Community License Agreement](LICENSE), use restrictions included. See
[NOTICE.md](NOTICE.md) for what is modified and for the other components.

## 🙏 Acknowledgements

Built on [LTX-2](https://github.com/Lightricks/LTX-2) by Lightricks and
[Code World Model](https://github.com/buaacyw/code-world-model) (the proxy and its encoding). Data rendered in
[CARLA](https://carla.org) and Unreal Engine; metrics with [LPIPS](https://github.com/richzhang/PerceptualSimilarity).

## 📖 Citation

```bibtex
@article{memcwm2026,
  title   = {MemCWM: Memory for Revisits in Code World Models},
  author  = {Duy Le Dinh Anh and Tingting Liao and Dequan Yang and Xuezhi Liang and Guangyi Liu},
  journal = {arXiv preprint arXiv:2612.06486},
  year    = {2026}
}
```

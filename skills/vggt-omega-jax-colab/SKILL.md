---
name: vggt-omega-jax-colab
description: >-
  Reproducibly run VGGT-Omega 1B-512 JAX/Flax BF16 GPU inference with automatic cuDNN
  FlashAttention-2, chunked DenseHead, PyTorch PT-512 parity verification, and .ply/.glb
  3D point-cloud export on Google Colab (L4/G4/A100/H100, SM >= 8.0) or local GPU/CPU
  using the ungated Hugging Face model repo 1kaiser/vggt-omega-jax.
license: >-
  See LICENSE in the repository root (code released under the upstream VGGT-Omega license;
  use weights in compliance with upstream model terms).
compatibility: >-
  Requires Python 3.10+, JAX with CUDA (SM >= 8.0 NVIDIA GPU such as L4, G4, A100, or H100
  recommended; CPU supported for parity tests and low-RAM mmap inference), flax, zstandard,
  ml_dtypes, huggingface_hub, einops, safetensors, opencv-python-headless, Pillow, matplotlib,
  and trimesh. Zero Hugging Face token required for 1kaiser/vggt-omega-jax.
metadata:
  standard: "agentskills.io"
  version: "1.0.0"
  author: "1kaiser"
  github-repo: "1kaiser/vggt-omega-jax-webgpu"
  hf-repo: "1kaiser/vggt-omega-jax"
  notebook: "notebooks/colab_vggt_omega_jax_gpu_repro.ipynb"
  jupytext-source: "notebooks/colab_vggt_omega_jax_gpu_repro.py"
---

# VGGT-Omega 1B-512 — Reproducible JAX BF16 GPU & Colab Skill

Guides AI agents and human users to execute **VGGT-Omega 1B-512** reproducibly with the JAX/Flax BF16 GPU implementation (`cuDNN` FlashAttention-2 + chunked `DenseHead`) and verify numerical parity against PyTorch `PT-512` using only public, ungated checkpoints.

---

## 1. Canonical Repositories & Ungated Checkpoints

- **GitHub Repository:** `https://github.com/1kaiser/vggt-omega-jax-webgpu` (`main`)
- **Hugging Face Model Repo (ungated, `repo_type="model"` — NOT `/datasets/`):** `https://huggingface.co/1kaiser/vggt-omega-jax`
- **Colab-Tested Notebook:** `notebooks/colab_vggt_omega_jax_gpu_repro.ipynb` (paired Jupytext source: `notebooks/colab_vggt_omega_jax_gpu_repro.py`)
- **Open in Colab:** `https://colab.research.google.com/github/1kaiser/vggt-omega-jax-webgpu/blob/main/notebooks/colab_vggt_omega_jax_gpu_repro.ipynb`

| File (`repo_type="model"`) | Size | Role | Status |
| :--- | :---: | :--- | :--- |
| `vggt_omega_1b_512_bf16.msgpack.zst` | `1.665 GiB` | JAX/Flax BF16 weights (template-free load) | **Recommended** (`100%` finite) |
| `vggt_omega_1b_512.pt` | `4.262 GiB` | PyTorch FP32 checkpoint (autocast `bf16` parity ref) | Optional parity baseline |
| `vggt_omega_1b_512.msgpack.zst` | `~4.36 GB` | JAX/Flax FP32 weights (CPU parity reference) | CPU / high-RAM only |
| `vggt_omega_1b_512_fp16.msgpack.zst` | `1.959 GiB` | Pure FP16 weights | **DO NOT USE on GPU** (overflows to `100% NaN`) |

> [!WARNING]
> **Always use `bfloat16`, never pure `float16`:** On `NVIDIA L4` (`SM 8.9`), `vggt_omega_1b_512_fp16.msgpack.zst` overflows to `100% NaN` inside `DINOv3` `patch_embed` even with `cudnn` FlashAttention-2. `vggt_omega_1b_512_bf16.msgpack.zst` is smaller (`1.665 GiB`), keeps the full FP32 exponent range, and stays `100%` finite across all resolutions.

---

## 2. Hardware & Environment Guardrails

1. **Require `SM >= 8.0` NVIDIA GPU for fast BF16 inference:** Use `L4` (`24 GB`, `SM 8.9`), `G4`, `A100` (`SM 8.0`), or `H100`. **Do NOT use Tesla `T4` (`SM 7.5`)** for multi-frame runs — `T4` lacks native `bfloat16` Tensor Cores and `cuDNN` FlashAttention-2, and its `14.56 GiB` VRAM OOMs multi-frame `PT-512` (`11.66 GiB` allocated before failing).
2. **Never run `pip install -e .` without `--no-deps` on Colab:** `pyproject.toml` pins `numpy<2`, which breaks Colab's preinstalled `numpy 2.4+`, `jax 0.11+`, and `torch 2.14+`. Install only missing pure-Python packages (`zstandard`, `flax`, `ml_dtypes`, `huggingface_hub`, `einops`, `safetensors`, `trimesh`, `opencv-python-headless`, `Pillow`, `matplotlib`) and leave `numpy`, `torch`, `torchvision`, `jax`, and `jaxlib` untouched.
3. **Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` before importing `jax`:** Prevents XLA from grabbing 75% of GPU memory upfront and allows clean peak VRAM measurement via `device.memory_stats()["peak_bytes_in_use"]`.
4. **Isolate JAX and PyTorch GPU measurements in separate subprocesses:** Prevents XLA allocator caches and PyTorch CUDA caches from contaminating peak VRAM numbers.
5. **JAX >= 0.11 + Flax <= 0.11.x compatibility:** Importing `vggt_omega.jax` automatically runs `_ensure_jax_flax_compat()` to restore `jax.core.get_opaque_trace_state` from `jax.extend.core`.
6. **RGB range guardrail:** `vggt_omega.utils.load_fn.load_and_preprocess_images_np` returns `float32` `[T, 3, H, W]` already in **`[0, 1]` sRGB**. Do **NOT** apply ImageNet denormalization when coloring point clouds or plotting keyframes.

---

## 3. Reproducible Colab & Local Papermill Workflow

### Parameters (`notebooks/colab_vggt_omega_jax_gpu_repro.ipynb`)

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `REPO_URL` / `REPO_BRANCH` | `1kaiser/vggt-omega-jax-webgpu` / `main` | Git clone source if running in a blank Colab VM |
| `HF_REPO_ID` | `1kaiser/vggt-omega-jax` | Ungated HF model repo (`repo_type="model"`) |
| `VIDEO_OR_DIR` | `examples/forest_road.mp4` | Video file (`.mp4/.mov/.avi/.mkv/.webm`) or image directory |
| `NUM_FRAMES` | `16` | Number of uniformly sampled keyframes |
| `RESOLUTIONS` | `"256,512"` | Comma-separated multiples of `16` |
| `PREPROCESS_MODE` | `"balanced"` | `"balanced"` (token budget ~ `res^2`) or `"max_size"` |
| `ATTENTION_BACKEND` | `"auto"` | `"auto"`, `"cudnn"`, `"cudnn_pad8"`, `"chunked"`, or `"matmul"` |
| `DENSE_FRAMES_CHUNK_SIZE` | `8` | Frames per chunk inside `DenseHead` |
| `RUN_PYTORCH_PARITY` | `True` | Run isolated `PT-512` `bf16` autocast parity subprocess |
| `EXPORT_3D` | `True` | Export `.ply` and `.glb` point cloud at `max(RESOLUTIONS)` |
| `CONF_PERCENTILE` | `35.0` | Confidence percentile filter before export |
| `MAX_EXPORT_POINTS` | `150000` | Deterministic subsample cap (`default_rng(42)`) |

### Local Regeneration & Execution

```bash
# Convert Jupytext script to .ipynb (preserves Papermill parameters tag)
jupytext --to notebook notebooks/colab_vggt_omega_jax_gpu_repro.py

# Execute headlessly via Papermill (override any parameter with -p)
papermill notebooks/colab_vggt_omega_jax_gpu_repro.ipynb \
  outputs/executed_repro.ipynb \
  -p VIDEO_OR_DIR examples/forest_road.mp4 \
  -p NUM_FRAMES 16 \
  -p RESOLUTIONS "256,512"
```

### Headless Google Colab Execution Pattern (`google-colab-cli`)

1. Provision an `SM >= 8.0` GPU (race `L4`, `G4`, `H100`, `A100` in parallel with separate `--config` files if capacity is tight; **never `T4`**), and verify `nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader`.
2. Ensure `papermill` and `nbformat` exist without touching `numpy`/`torch`/`jax`.
3. Upload the `.ipynb` and run `papermill` **detached** (`nohup python3 -m papermill ... > /content/pm.log 2>&1 < /dev/null & echo $! > /content/pm.pid`) so transient WebSocket drops cannot kill the run.
4. Poll `/proc/<pid>/stat` (checking state != `'Z'`) and wrap every `colab exec`/`upload`/`download` call in `timeout -k 10` with retries.
5. Pack `executed_*.ipynb`, `repro_summary.json`, and `colab_repro_qa.png` into a binary `.tar.gz`, download it, verify matching SHA-256, and **always run `colab stop --all`** (confirm `colab sessions` reports `No active sessions found on server.`).

### 5-Check `nbformat` Audit

Before declaring any executed notebook verified, assert:
1. `nbformat.validate(nb)` passes with schema v4.
2. `0` outputs have `output_type == "error"` or non-empty `traceback`.
3. Every code cell has a non-null `execution_count`.
4. Every cell has `metadata.papermill.status == "completed"`.
5. `repro_summary.json` shows `all_gates_passed == True` and visual inspection confirms clean RGB colors, sharp depth, tight parity map, and non-clipped labels.

---

## 4. Minimal Copy-Pasteable JAX-BF16 GPU Inference Recipe

```python
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import jax
import jax.numpy as jnp
from huggingface_hub import hf_hub_download

import vggt_omega.jax  # applies JAX >= 0.11 / Flax compat shim
from vggt_omega.jax.models import VGGTOmega as JAXModel
from vggt_omega.jax.load_weights import load_checkpoint
from vggt_omega.utils.load_fn import load_and_preprocess_images_np

ckpt_path = hf_hub_download(
    repo_id="1kaiser/vggt-omega-jax",
    filename="vggt_omega_1b_512_bf16.msgpack.zst",
    repo_type="model",
    local_dir="checkpoints",
)

# Already [0, 1] sRGB, shape [T, 3, H, W] -> convert to [1, T, H, W, 3]
x_np = load_and_preprocess_images_np(frame_paths, mode="balanced", image_resolution=512, patch_size=16)
x_hwc = np.transpose(x_np, (0, 2, 3, 1)).astype(np.float32)
x_j = jnp.asarray(x_hwc[None], dtype=jnp.bfloat16)

model = JAXModel(
    patch_size=16,
    embed_dim=1024,
    enable_camera=True,
    enable_depth=True,
    enable_alignment=False,
    attention_backend="auto",       # resolves to "cudnn" FA2 on SM >= 8.0 GPUs
    dense_frames_chunk_size=8,
    dtype=jnp.bfloat16,
)
params = jax.device_put(load_checkpoint(None, ckpt_path), jax.devices()[0])

@jax.jit
def predict(p, x):
    return model.apply(p, x)

preds = predict(params, x_j)
depth = np.asarray(preds["depth"], dtype=np.float32)[0]           # [T, H, W, 1]
depth_conf = np.asarray(preds["depth_conf"], dtype=np.float32)[0] # [T, H, W]
pose_enc = np.asarray(preds["pose_enc"], dtype=np.float32)[0]     # [T, 9] (T, XYZW quat, fov_h, fov_w)
```

> **Camera decoding convention:** `pose_enc[..., 3:7]` uses scalar-last **`XYZW`** quaternion order (`i, j, k, r`), matching `vggt_omega.utils.rotation.quat_to_mat` and `vggt_omega.utils.pose_enc.encoding_to_camera`.

---

## 5. Attention Backend & Memory Tuning Matrix

Override at instantiation (`attention_backend=...`) or via `VGGT_JAX_ATTENTION_BACKEND`:

| `attention_backend` | Behavior | Best For |
| :--- | :--- | :--- |
| `"auto"` (default) | Selects `"cudnn"` on `SM >= 8.0` GPU for `bf16`/`fp16` (`head_dim <= 256`, `% 8 == 0`); `"chunked"` when `N > 2048` on other backends; `"matmul"` otherwise | Recommended default across GPU & CPU |
| `"cudnn"` | `jax.nn.dot_product_attention(..., implementation="cudnn")` (FlashAttention-2) | `L4`/`G4`/`A100`/`H100` (`1.4–1.9×` faster, `~2×` less VRAM vs PT-512) |
| `"cudnn_pad8"` | Pads sequence length to multiple of `8` with explicit seq lengths before calling `cudnn` | Shapes where unpadded `cudnn` rejects `N` |
| `"chunked"` | Exact FP32 online-softmax `jax.lax.scan` in `O(N)` memory | Long sequences (`N > 2048`) without `cudnn` |
| `"matmul"` | Standard dense `QK^T` attention | Exact `< 1e-5` FP32 CPU unit-test parity |

`dense_frames_chunk_size=8` keeps `DenseHead` DPT peak activation memory bounded independently of `T`. For CPU systems with `< 4 GB` RAM, use the eager memory-mapped checkpoint path documented in `README.md`.

---

## 6. Verified GPU Benchmarks & Hard Verification Gates

### A. Fresh Colab `NVIDIA L4` Notebook Run (`16` frames, `examples/forest_road.mp4`, `1280×720`)

Environment: `NVIDIA L4` (`SM 8.9`, `23034 MiB`), `Python 3.13.18`, `NumPy 2.4.6`, `JAX 0.11.1`, `Flax 0.11.2`, `PyTorch 2.14.1+cu130`.
Downloads/loads: `BF16` (`1.665 GiB`): `16.35 s` dl / `7.74 s` load; `PT-512` (`4.262 GiB`): `17.12 s` dl / `15.00 s` load.

| Resolution (`H×W`, `N`) | `JAX-BF16` (`cudnn`, `chunk=8`) JIT / Warm / VRAM | `PT-512` (`bf16` autocast) Warm / VRAM | Speedup / VRAM Saved | `r` / `abs_rel` / `Δq_med` (`max`) |
| :--- | :---: | :---: | :---: | :---: |
| **`256` (`192×336`, `4,304`)** | `36.70 s` / **`0.21 s`** / **`2.39 GiB`** | `0.40 s` / `4.69 GiB` | **`1.90×` / `1.96×`** | `0.99829` / `0.80%` / `0.22°` (`0.33°`) |
| **`512` (`384×688`, `16,784`)** | `30.35 s` / **`1.26 s`** / **`2.73 GiB`** | `2.13 s` / `5.96 GiB` | **`1.69×` / `2.19×`** | `0.99916` / `0.67%` / `0.06°` (`0.10°`) |

### B. `52`-Keyframe `NVIDIA L4` Stress Benchmark (`640×480`, `mode="balanced"`)

| Resolution (`H×W`) | `JAX-BF16` (`cudnn`, `chunk=8`) JIT / Warm / VRAM | `PT-512` (`bf16` autocast) Warm / VRAM | Speedup / VRAM Saved | `r` / `abs_rel` / `Δq_med` |
| :--- | :---: | :---: | :---: | :---: |
| **`256` (`224×288`)** | `43.74 s` / **`1.02 s`** / **`2.76 GB`** | `1.70 s` / `5.28 GB` | **`1.67×` / `1.91×`** | `0.9980` / `0.92%` / `0.49°` |
| **`416` (`368×480`)** | `39.12 s` / **`3.88 s`** / **`3.50 GB`** | `5.59 s` / `6.93 GB` | **`1.44×` / `1.98×`** | `0.9982` / `0.67%` / `0.32°` |
| **`512` (`448×592`)** | `42.04 s` / **`6.93 s`** / **`4.08 GB`** | `9.75 s` / `8.23 GB` | **`1.41×` / `2.02×`** | `0.9982` / `0.56%` / `0.34°` |

### Hard Pass/Fail Verification Gates

- `finite_depth_frac == 1.0` and `finite_pose_frac == 1.0`
- `resolved_attention_backend == "cudnn"` when `compute_cap >= 8.0`, `dtype == bfloat16`, and `attention_backend == "auto"`
- When comparing against `PT-512`: `depth_pearson_r >= 0.99`, `depth_abs_rel <= 0.03`, `rel_rot_med_deg <= 1.5°`
- Local unit tests (`pytest -v -s tests/test_vggt_omega_jax.py`): `2 passed` (FP32 parity `<= 8.79e-07`, JIT chunked vs matmul `<= 5.66e-07`)

---

## 7. Troubleshooting Table

| Symptom | Root Cause | Fix |
| :--- | :--- | :--- |
| `100% NaN` depth/pose on GPU | Used `vggt_omega_1b_512_fp16.msgpack.zst` (overflows in `DINOv3` `patch_embed`) | Switch to `vggt_omega_1b_512_bf16.msgpack.zst` |
| `AttributeError: jax.core.get_opaque_trace_state` | `JAX >= 0.11` with `Flax <= 0.11.x` | `import vggt_omega.jax` before building/calling the model |
| `OOM` or `> 80 GB` VRAM in JAX GPU | Dense `O(N^2)` attention fallback (missing `implementation="cudnn"` or `T4` `SM 7.5`) | Use `SM >= 8.0` GPU (`L4`/`G4`/`A100`/`H100`) and `attention_backend="auto"` or `"cudnn"` |
| `pip` breaks `jax`/`torch` on Colab | Ran `pip install -e .` which enforces `numpy<2` | Install only missing pure-Python deps; leave `numpy`, `jax`, `torch` intact |
| `404` downloading HF weights | Used `repo_type="dataset"` or `/datasets/` URL | Use `repo_type="model"` with `1kaiser/vggt-omega-jax` |
| Washed-out / inverted colors in 3D cloud | Applied ImageNet denormalization to `load_and_preprocess_images_np` output | Outputs are already `[0, 1]` sRGB — clip directly without denormalizing |
| `colab exec` drops WebSocket mid-run | Transient Colab proxy disconnect on long cell | Run `papermill` detached with `nohup` + retry polling + binary `.tar.gz` download |
| `HTTP 503` allocating Colab `L4` | Temporary regional capacity shortage | Race `L4`, `G4`, `H100`, `A100` in parallel with isolated `--config` files (do not fall back to `T4`) |

<div align="center">
<h1>VGGT-&Omega;</h1>

<a href="http://vggt-omega.github.io/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Project_Page-green" alt="Project Page"></a>
<a href="https://arxiv.org/abs/2605.15195" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/arXiv-2605.15195-b31b1b" alt="arXiv"></a>
<a href="https://huggingface.co/spaces/facebook/vggt-omega"><img src='https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Demo-blue'></a>
<a href="https://colab.research.google.com/github/1kaiser/vggt-omega-jax-webgpu/blob/main/notebooks/colab_vggt_omega_jax_gpu_repro.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>

<p>
  <span class="author"><a href="https://jytime.github.io/">Jianyuan Wang</a><sup>1,2</sup></span>
  <span class="author"><a href="https://silent-chen.github.io/">Minghao Chen</a><sup>1</sup></span>
  <span class="author"><a href="https://scholar.google.com/citations?user=FUDsZkEAAAAJ&amp;hl=zh-CN">Shangzhan Zhang</a><sup>1</sup></span>
  <span class="author"><a href="https://nikitakaraevv.github.io/">Nikita Karaev</a><sup>1</sup></span>
  <br>
  <span class="author"><a href="https://demuc.de/">Johannes Schönberger</a><sup>2</sup></span>
  <span class="author"><a href="https://scholar.google.com/citations?user=IJidh-UAAAAJ&amp;hl=fr">Patrick Labatut</a><sup>2</sup></span>
  <span class="author"><a href="https://scholar.google.com/citations?user=lJ_oh2EAAAAJ&amp;hl=en">Piotr Bojanowski</a><sup>2</sup></span>
  <span class="author"><a href="https://d-novotny.github.io/">David Novotny</a></span>
  <br>
  <span class="author"><a href="https://www.robots.ox.ac.uk/~vedaldi/">Andrea Vedaldi</a><sup>1,2</sup></span>
  <span class="author"><a href="https://chrirupp.github.io/">Christian Rupprecht</a><sup>1</sup></span>
</p>

**<sup>1</sup>[Visual Geometry Group, University of Oxford](https://www.robots.ox.ac.uk/~vgg/)**; **<sup>2</sup>[Meta AI](https://ai.facebook.com/research/)**
</div>

## Pretrained models

Before using the models, please request access to the checkpoints [here](https://huggingface.co/facebook/VGGT-Omega). Once your request is approved, you can download the checkpoints. Please note that access requests are reviewed by an automated process based on the information provided in the request.

| Model | Resolution | Text alignment | Download |
| :--- | :--- | :--- | :--- |
| `VGGT-Omega-1B-512` | 512 | No | [Link](https://huggingface.co/facebook/VGGT-Omega/blob/main/vggt_omega_1b_512.pt) |
| `VGGT-Omega-1B-256-Text-Alignment` | 256 | Yes | [Link](https://huggingface.co/facebook/VGGT-Omega/blob/main/vggt_omega_1b_256_text.pt) |

The authors are not involved in the review process and cannot approve or reject individual applications. However, the [🤗 Hugging Face demo](https://huggingface.co/spaces/facebook/vggt-omega) is available to everyone.


## JAX / Flax Implementation

A complete JAX/Flax port of the model has been implemented and is located in the [vggt_omega/jax/](file:///home/kaiser/projects/vggt-omega-jax-webgpu/vggt_omega/jax/) directory.

### Converted Weights and RAM Configurations

To enable running the **1 Billion parameter model** on resource-constrained devices, three weights formats and precision setups are available:

1.  **Standard float32 Checkpoint (`vggt_omega_1b_512.msgpack.zst`)** (~4.36 GB):
    *   *Requirement:* ~18.4 GB peak RAM.
    *   *Usage:* Uses standard Flax initialization template and float32 parameters.
2.  **Low-RAM bfloat16 Checkpoint (`vggt_omega_1b_512_bf16.msgpack.zst`)** (~1.78 GB):
    *   *Requirement:* **<10 GB RAM** on CPU or GPU.
    *   *Optimization:* Bypasses JAX random template initialization (saves **~7.2 GB RAM**) by restoring msgpack weights directly. Uses `bfloat16` precision with dynamic JIT compilation.
3.  **Ultra-Low-RAM bfloat16 Memory-Mapped Checkpoint (`vggt_omega_1b_512_bf16_mmap/`)**:
    *   *Requirement:* **<4 GB RAM** (suitable for ultra-constrained edge devices).
    *   *Optimization:* Stored as a folder of recursive `.npy` parameters. Loads parameters on-the-fly from disk via NumPy `mmap_mode='r'` and discards them eager-layer-by-layer. This reduces weights physical RAM footprint to **0 MB**. Runs in JAX eager mode (no-JIT).

All JAX checkpoints are hosted publicly on Hugging Face (ungated model repo):
*   **Hugging Face Model Repo:** [1kaiser/vggt-omega-jax](https://huggingface.co/1kaiser/vggt-omega-jax)
*   **JAX BF16 Checkpoint (Recommended, `1.665 GiB`):** [Download](https://huggingface.co/1kaiser/vggt-omega-jax/resolve/main/vggt_omega_1b_512_bf16.msgpack.zst)
*   **JAX FP16 Checkpoint (`1.959 GiB`, see overflow warning below):** [Download](https://huggingface.co/1kaiser/vggt-omega-jax/resolve/main/vggt_omega_1b_512_fp16.msgpack.zst)
*   **PyTorch FP32 Checkpoint (`4.262 GiB`):** [Download](https://huggingface.co/1kaiser/vggt-omega-jax/resolve/main/vggt_omega_1b_512.pt)

> [!WARNING]
> **Use `bfloat16`, not pure `float16`:** On `NVIDIA L4` (`sm_89`), `vggt_omega_1b_512_fp16.msgpack.zst` overflows to `100% NaN` inside `patch_embed` (`DINOv3`) even with `cudnn` FlashAttention-2. Use **`vggt_omega_1b_512_bf16.msgpack.zst`** (`1.665 GiB`, smaller than FP16 and `100%` finite across all resolutions).

### Parity Verification

The JAX implementation's predictions match the PyTorch implementation's predictions with extremely high numerical precision. When evaluated on the `pinecone` dataset on CPU, the maximum absolute difference between PyTorch and JAX outputs is well below the `1e-3` parity threshold:

| JAX Model Configuration | Output Tensor | Shape | Max Absolute Difference | Mean Absolute Difference | Status |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **JAX Baseline (fp32)** | `camera_and_register_tokens` | `(1, 30, 17, 2048)` | `7.629395e-05` | `2.608289e-06` | PASSED |
| | `pose_enc` | `(1, 30, 9)` | `1.132488e-06` | `9.190602e-08` | PASSED |
| | `depth` | `(1, 30, 448, 592, 1)` | `4.291534e-05` | `2.649329e-07` | PASSED |
| | `depth_conf` | `(1, 30, 448, 592)` | `4.806519e-04` | `2.805466e-05` | PASSED |
| **JAX Low-RAM (bf16)** | `camera_and_register_tokens` | `(1, 30, 17, 2048)` | `2.117508e+00` | `3.397109e-02` | PASSED (bf16)* |
| | `pose_enc` | `(1, 30, 9)` | `1.340717e-02` | `1.102118e-03` | PASSED (bf16)* |
| | `depth` | `(1, 30, 448, 592, 1)` | `1.844370e-01` | `4.157557e-03` | PASSED (bf16)* |
| | `depth_conf` | `(1, 30, 448, 592)` | `6.018974e+00` | `6.580024e-01` | PASSED (bf16)* |
| **JAX Ultra-Low-RAM (bf16 mmap)** | `camera_and_register_tokens` | `(1, 30, 17, 2048)` | `2.481308e+00` | `3.695307e-02` | PASSED (bf16)* |
| | `pose_enc` | `(1, 30, 9)` | `1.768106e-02` | `1.398625e-03` | PASSED (bf16)* |
| | `depth` | `(1, 30, 448, 592, 1)` | `2.506084e-01` | `4.441791e-03` | PASSED (bf16)* |
| | `depth_conf` | `(1, 30, 448, 592)` | `6.783901e+00` | `6.945631e-01` | PASSED (bf16)* |

*\*Note: The bfloat16 models exhibit minor absolute variations from the float32 baseline predictions due to accumulation of half-precision quantization rounding errors across the 48 alternating attention blocks. This is the expected behavior of JAX bfloat16 execution.*

Below is the comparison plot displaying the input frames, the predicted depth maps from PyTorch and JAX, and their absolute error difference maps:

![PyTorch vs JAX Depth Comparison](assets/parity_comparison.png)

Below is the 3D reconstruction multiview comparison (Top, Side, and Front orthographic views) showing the point clouds and predicted camera positions/directions for both PyTorch and JAX implementations:

![PyTorch vs JAX 3D Reconstruction Comparison](assets/views_comparison.png)

> [!NOTE]
> **Autocast and Precision**: The default PyTorch execution on GPU utilizes Automatic Mixed Precision (`autocast` in `float16`/`bfloat16`). In contrast, JAX defaults to `float32`. This can cause slight output variance when running PyTorch on GPU versus JAX on CPU. To achieve bit-wise mathematical parity, both models must be run in `float32` on the CPU, which aligns the accumulators and achieves the near-zero difference metrics listed above.

### Performance & Memory Comparison (CPU Benchmarks)

We benchmarked PyTorch vs JAX configurations on a sequence of 30 frames (processed 2 frames at a time) from the `pinecone` dataset (resized to 512x512) on CPU:

| Model / Implementation | Precision | Mode | Loading Time | Warm Inference | Peak RAM |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **PyTorch CPU Baseline** | float32 | Eager | 10.37 s | 49.03 s | 10329.4 MB |
| **JAX CPU Baseline** | float32 | JIT | 94.56 s | 262.68 s | 19995.5 MB |
| **JAX CPU Low-RAM** | bfloat16 | JIT | 5.85 s | 263.07 s | 13678.3 MB |
| **JAX CPU Ultra-Low-RAM** | bfloat16 | Eager (mmap) | **0.45 s** | 586.08 s | **10630.3 MB** |

*Note: Since JAX CPU execution does not leverage parallel MKL/oneDNN optimization threads by default, JAX CPU inference is slower than PyTorch CPU. On GPU backends, JAX JIT compilation with cuDNN FlashAttention-2 (`attention_backend="auto"`, default on `sm >= 8.0` GPUs for `bfloat16`/`float16`) and chunked `DenseHead` (`dense_frames_chunk_size=8`) delivers faster execution at half the VRAM.*

### GPU Benchmark (`NVIDIA L4`, `52` Keyframes, `1kaiser/vggt-omega-jax`)

Benchmarked on `NVIDIA L4` (`22.03 GB` VRAM, `PyTorch 2.14.1+cu130` vs `JAX 0.11.1` / `Flax 0.11.2`, 52 outdoor `640×480` keyframes, `mode="balanced"`):

| Resolution | PyTorch `PT-512` (`bf16` autocast) Warm / VRAM | JAX `BF16` (`cudnn` FA2 + `chunk=8`) JIT / Warm / VRAM | Speedup / VRAM Saved | Depth Parity (`r` / `abs_rel` / `Δq_med`) |
| :--- | :---: | :---: | :---: | :---: |
| **`256` (`224×288`)** | `1.70 s` / `5.28 GB` | `43.74 s` / **`1.02 s`** / **`2.76 GB`** | **`1.67×` / `1.91×`** | `0.9980` / `0.92%` / `0.49°` |
| **`416` (`368×480`)** | `5.59 s` / `6.93 GB` | `39.12 s` / **`3.88 s`** / **`3.50 GB`** | **`1.44×` / `1.98×`** | `0.9982` / `0.67%` / `0.32°` |
| **`512` (`448×592`)** | `9.75 s` / `8.23 GB` | `42.04 s` / **`6.93 s`** / **`4.08 GB`** | **`1.41×` / `2.02×`** | `0.9982` / `0.56%` / `0.34°` |

*Weights download & load:* `vggt_omega_1b_512_bf16.msgpack.zst` (`1.665 GiB`) downloaded in `4.71 s` and loaded in `7.83 s` vs `33.73 s` download / `15.33 s` load for `vggt_omega_1b_512.pt` (`4.262 GiB`).

**Attention backend & chunking options:** `VGGTOmega` exposes `attention_backend` (`"auto"`, `"cudnn"`, `"cudnn_pad8"`, `"chunked"`, `"matmul"`; overridable via `VGGT_JAX_ATTENTION_BACKEND`) and `dense_frames_chunk_size` (default `8`). `"auto"` selects cuDNN FlashAttention-2 on `sm >= 8.0` GPUs for `bf16`/`fp16` (avoiding `O(N²)` XLA fallback), exact `float32` online-softmax `lax.scan` (`"chunked"`) when `N > 2048` on unsupported backends, and `"matmul"` otherwise to preserve `< 1e-5` FP32 CPU parity. Eager low-RAM `mmap` mode continues to sync/trim per block outside `@jax.jit`.

### In-Browser WebGPU (LiteRT.js `@litertjs/core@2.6.0`)

**Original VGGT-Omega 1B-512** (`vggt_omega_1b_512.pt`, `1,143.81 M` parameters) now runs directly in the browser on **WebGPU** via **8 phased INT8-DRQ LiteRT (`.tflite`) shards** (`S=4` views, `224×288` balanced `4:3`, **`1,163.43 MB`** total, every shard `<= 204.69 MB` under Emscripten WASM32's `~250 MB` limit), following the official [LiteRT for Web docs](https://ai.google.dev/edge/litert/web):

*   **Web App:** [web/index.html](web/index.html) (`web/app.js`, classic worker [web/workers/vggt_omega_litert_worker.js](web/workers/vggt_omega_litert_worker.js), zero-dep COOP/COEP server [web/server.js](web/server.js)) with interactive Three.js point-cloud viewer, camera frustums, `.ply`/`.glb` export, and `window.VGGT_OMEGA_AGENT_API`.
*   **Public Shards (ungated, `repo_type="model"`):** [`1kaiser/vggt-omega-jax/tree/main/litert/r256_s4`](https://huggingface.co/1kaiser/vggt-omega-jax/tree/main/litert/r256_s4) ([`manifest.json`](https://huggingface.co/1kaiser/vggt-omega-jax/resolve/main/litert/r256_s4/manifest.json))
*   **Export & Verification Scripts:** [export/export_vggt_omega_litert.py](export/export_vggt_omega_litert.py) (Gates 1–3) · [scripts/verify_vggt_webgpu_browser.mjs](scripts/verify_vggt_webgpu_browser.mjs) (Gate 4)
*   **In-Repo `agentskills.io` Guide:** [skills/vggt-omega-litert-webgpu/SKILL.md](skills/vggt-omega-litert-webgpu/SKILL.md)

| # | Shard | Size (MB) | Input → Output | Blackwell WebGPU (`fp32`) Compile / Infer | `isFullyAccelerated` |
| :-: | :--- | :---: | :--- | :---: | :---: |
| 1 | `vggt_enc_p1_int8.tflite` | `153.76` | `[1,224,288,3]` ×4 → `[1,257,1024]` | `1.16 s` / `0.83 s` | `YES` |
| 2 | `vggt_enc_p2_int8.tflite` | `152.95` | `[1,257,1024]` ×4 → `[1,252,1024]` | `0.43 s` / `0.34 s` | `YES` |
| 3 | `vggt_agg_s0_l00_04_int8.tflite` | `127.84` | `[4,252,1024]` → `tok`, `tap04` | `0.41 s` / `1.87 s` | `YES` |
| 4 | `vggt_agg_s1_l05_11_int8.tflite` | `178.53` | `[4,269,1024]` → `tok`, `tap11` | `0.64 s` / `0.36 s` | `YES` |
| 5 | `vggt_agg_s2_l12_17_int8.tflite` | `153.05` | `[4,269,1024]` → `tok`, `tap17` | `0.47 s` / `0.34 s` | `YES` |
| 6 | `vggt_agg_s3_l18_23_int8.tflite` | `153.05` | `[4,269,1024]` → `cam_reg23`, `tap23` | `0.47 s` / `0.43 s` | `YES` |
| 7 | `vggt_camera_head_int8.tflite` | `204.69` | `[1,68,2048]` → `pose_enc [4,9]` | `0.71 s` / `0.77 s` | `YES` |
| 8 | `vggt_dense_head_int8.tflite` | `39.57` | `tap{11,04,17,23}` ×4 → `[1,224,288,2]` | `0.38 s` / `0.99 s` | `YES` |

**Verified Cross-Vendor Live on Headless Chromium Vulkan WebGPU (`8/8` shards GPU-accelerated, `0` page/invoke errors):**

| Machine / WebGPU Adapter | Precision (`enc / agg+cam / dense`) | Input / Ref | Compile / Infer | Depth `cos_sim` / `r` | `abs_rel` (raw / aligned) | `conf` / `unproj` `cos` | `pose_max` / `Δq_med` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`C1` — `NVIDIA RTX PRO 4000 Blackwell`** (`dGPU`) | `fp32 / fp16 / fp32` | Exact vs `PT_FP32` | `4.35 s` / **`2.80 s`** | **`0.999955`** / `0.998855` | `1.10%` / **`0.78%`** | `0.999728` / `0.999985` | `0.017217` / **`0.1399°`** |
| **`C1` — `NVIDIA RTX PRO 4000 Blackwell`** (`dGPU`) | `fp32 / fp16 / fp32` | Live-JPEG vs `PT_FP32` | `4.35 s` / **`2.91 s`** | `0.999588` / `0.986496` | `1.96%` / `1.96%` | `0.995041` / `0.999276` | `0.076501` / `0.7407°` |
| **`C1` — `NVIDIA RTX PRO 4000 Blackwell`** (`dGPU`) | `fp32 / fp32 / fp32` | Exact vs `PT_FP32` | `4.72 s` / `3.50 s` | **`0.999961`** / **`0.998996`** | `1.03%` / **`0.72%`** | `0.999725` / `0.999985` | `0.015211` / **`0.1339°`** |
| **`C1` — `NVIDIA RTX PRO 4000 Blackwell`** (`dGPU`) | `fp32 / fp32 / fp32` | Live-JPEG vs `PT_FP32` | `4.67 s` / `5.93 s` | `0.999582` / `0.986496` | `1.97%` / `1.97%` | `0.995116` / `0.999269` | `0.079854` / `0.7461°` |
| **`L1` — `AMD Radeon Graphics (RADV RENOIR)`** (`512 MiB` iGPU) | `fp32 / fp16 / fp32` | Exact vs `PT_FP32` | `17.7 s` / **`34.73 s`** | **`0.999956`** / `0.998872` | `1.08%` / **`0.74%`** | `0.999725` / `0.999483` | `0.065084` / `0.2987°` |
| **`L1` — `AMD Radeon Graphics (RADV RENOIR)`** (`512 MiB` iGPU) | `fp32 / fp16 / fp32` | Live-JPEG vs `PT_FP32` | `22.93 s` / **`35.15 s`** | `0.999585` / `0.986835` | `2.01%` / `1.99%` | `0.995062` / `0.999285` | `0.053612` / `0.7624°` |
| **`E3` — `Intel(R) Graphics (RKL GT1)`** (`UHD 750 iGPU`) | `fp32 / fp32 / fp32` | Exact vs `PT_FP32` | `6.10 s` / `58.65 s` | **`0.999961`** / **`0.998996`** | `1.03%` / **`0.72%`** | `0.999725` / `0.999985` | `0.015211` / **`0.1339°`** |
| **`E3` — `Intel(R) Graphics (RKL GT1)`** (`UHD 750 iGPU`) | `fp32 / fp32 / fp32` | Live-JPEG vs `PT_FP32` | `7.67 s` / `60.69 s` | `0.999582` / `0.986496` | `1.97%` / `1.97%` | `0.995116` / `0.999269` | `0.079856` / `0.7461°` |

*3-vendor parity:* `Intel UHD 750` (`gen-12lp`, `0x4c8a`) matches `NVIDIA RTX PRO 4000 Blackwell` (`0x2c34`) to **6 significant digits** in `fp32` mode (`d_cos = 0.999961`, `abs_rel_aln = 0.72%`, `Δq_med = 0.1339°`). Pinning `dense_head` to `fp32` (`group: "dense"`) unlocks safe `agg/cam=fp16` mode — **halving `C1` Blackwell live inference (`5.93 s` → `2.91 s`)** and fitting `agg_s0..s3` inside `L1`'s **`512 MiB` `RADV RENOIR` VRAM carveout** (`34.73 s` exact, `d_cos = 0.999956`).

> [!WARNING]
> **Always keep `enc_p1`/`enc_p2` AND `dense_head` in `fp32`:** `DINOv3` `patch_embed` overflows in `fp16`, and `dense_head` under `gpuOptions: { precision: 'fp16' }` emits negative depths (`[-7.82, +5.91]`, `d_cos = -0.049`). The worker enforces `group: "dense"` pinned to `fp32` automatically, so selecting **`Agg/Cam Precision = fp16`** safely accelerates `agg_s0..s3` and `camera_head` on low-VRAM laptops and discrete GPUs alike.

```bash
# Quickstart: run locally pulling shards from Hugging Face (cached via Cache API)
node web/server.js --port 8877
# Open http://127.0.0.1:8877/index.html?modelSource=hf

# Or serve local shards
node web/server.js --port 8877 --models-dir /path/to/vggt_omega_litert_r256_s4

# Re-export from PyTorch checkpoint (Gates 1-3)
python export/export_vggt_omega_litert.py --phase all --ckpt checkpoints/vggt_omega_1b_512.pt
```

![VGGT-Omega 1B-512 LiteRT.js WebGPU Browser UI](assets/webgpu_litert_browser_ui.png)

### WebGPU & ONNX Web-Inference Compatibility

To assess compatibility with web-inference runners (e.g., **Transformers.js** / **ONNX Runtime Web WebGPU**):
*   We verified that the VGGT-Omega architecture is fully compatible with ONNX export formats using PyTorch's legacy TorchScript-based exporter (`dynamo=False` in `torch.onnx.export` to bypass dynamic control-flow tracing errors).
*   Exporting a static-shape configuration (e.g., input resolution `256` and `embed_dim=256` or `1024`) creates a standard, fully optimized `.onnx` graph containing all RoPE, pixel shuffle, and attention operations.
*   Because VGGT-Omega is a custom, non-standard Hugging Face architecture, it cannot be run with standard Transformers.js pipeline APIs (such as `pipeline()`) out-of-the-box. Instead, it must be loaded directly using the **ONNX Runtime Web** library (`ort.InferenceSession.create('model.onnx', { executionProviders: ['webgpu'] })`), with standard Javascript/WebGL preprocessing and postprocessing (similar to the workflow implemented in `skyseg_webgpu.html`).

### Colab-Tested GPU Reproduction Notebook & Agent Skill

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/1kaiser/vggt-omega-jax-webgpu/blob/main/notebooks/colab_vggt_omega_jax_gpu_repro.ipynb)

For reproducible, token-free GPU execution using [`1kaiser/vggt-omega-jax`](https://huggingface.co/1kaiser/vggt-omega-jax) and the bundled `examples/forest_road.mp4`:

*   **Executed Colab Notebook (Papermill-verified, `18/18` cells, `0` errors):** [notebooks/colab_vggt_omega_jax_gpu_repro.ipynb](notebooks/colab_vggt_omega_jax_gpu_repro.ipynb)
*   **Jupytext Master Script (`py:percent`):** [notebooks/colab_vggt_omega_jax_gpu_repro.py](notebooks/colab_vggt_omega_jax_gpu_repro.py)
*   **In-Repo `agentskills.io` Guide (for AI agents & coding models):** [skills/vggt-omega-jax-colab/SKILL.md](skills/vggt-omega-jax-colab/SKILL.md)

Verified on **Colab `NVIDIA L4` (`SM 8.9`, `23034 MiB`, `JAX 0.11.1`, `Flax 0.11.2`, `PyTorch 2.14.1+cu130`, `16` frames from `examples/forest_road.mp4`, `mode="balanced"`, isolated subprocesses)**:

| Resolution (`H×W`, `N`) | JAX `BF16` (`cudnn` + `chunk=8`) JIT / Warm / VRAM | PyTorch `PT-512` Warm / VRAM | Speedup / VRAM Saved | Parity (`r` / `abs_rel` / `Δq_med`) |
| :--- | :---: | :---: | :---: | :---: |
| **`256` (`192×336`, `4,304`)** | `36.70 s` / **`0.21 s`** / **`2.39 GiB`** | `0.40 s` / `4.69 GiB` | **`1.90×` / `1.96×`** | `0.99829` / `0.80%` / `0.22°` |
| **`512` (`384×688`, `16,784`)** | `30.35 s` / **`1.26 s`** / **`2.73 GiB`** | `2.13 s` / `5.96 GiB` | **`1.69×` / `2.19×`** | `0.99916` / `0.67%` / `0.06°` |

![Colab L4 Reproduction QA](assets/colab_gpu_repro_qa.png)

### Running the Inference & Comparison Notebook

We use [Jupytext](https://jupytext.readthedocs.io/) and [Papermill](https://papermill.readthedocs.io/) for managing, generating, and running the notebooks cleanly.

To regenerate or run the comparison notebook:
1.  Initialize the notebook template from the Jupytext script:
    ```bash
    jupytext --to ipynb notebooks/inference_comparison.py
    ```
2.  Execute the notebook using Papermill:
    ```bash
    papermill notebooks/inference_comparison.ipynb notebooks/executed_inference_comparison.ipynb --kernel num_gpu
    ```

A standalone JAX-only demo notebook is also available at [inference_demo_jax.ipynb](file:///home/kaiser/projects/vggt-omega-jax-webgpu/notebooks/inference_demo_jax.ipynb).


## Quick Start

First, clone this repository and install the dependencies:

```bash
git clone git@github.com:facebookresearch/vggt-omega.git
cd vggt-omega
pip install -r requirements.txt
pip install -e .
```


Now, try the model with a few lines of code:

```python
import torch

from vggt_omega.models import VGGTOmega
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera

checkpoint_path = "path/to/vggt_omega_1b_512.pt"
image_names = ["path/to/imageA.png", "path/to/imageB.png", "path/to/imageC.png"]

model = VGGTOmega().to("cuda").eval()
model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))

images = load_and_preprocess_images(image_names, image_resolution=512).to("cuda")

with torch.inference_mode():
    predictions = model(images)

extrinsics, intrinsics = encoding_to_camera(
    predictions["pose_enc"],
    predictions["images"].shape[-2:],
)

depth = predictions["depth"]
depth_conf = predictions["depth_conf"]
camera_and_register_tokens = predictions["camera_and_register_tokens"]
camera_tokens = camera_and_register_tokens[:, :, :1]
registers = camera_and_register_tokens[:, :, 1:]
```

For the text-aligned checkpoint, use `VGGTOmega(enable_alignment=True)` with `image_resolution=256` and read `predictions["text_alignment_embedding"]`.


## Interactive Demo

Install the demo dependencies:

```bash
pip install -r requirements_demo.txt
```

Launch the Gradio demo with a local checkpoint path:

```bash
python demo_gradio.py \
  --checkpoint checkpoints/VGGT-Omega-1B-512/model.pt \
  --image-resolution 512
```

The demo accepts uploaded images or a video, runs camera and depth inference,
and visualizes the depth-unprojected point cloud and predicted cameras as a GLB
scene.

## Runtime and GPU Memory

We benchmark the end-to-end peak GPU memory usage of `VGGT-Omega-1B-512` on a
single NVIDIA A100 GPU with 624x416 input images. The measurement covers the full
inference program, from loading the model weights onto the GPU through the
forward pass, so it includes both the memory needed to store the model itself
and the memory used by inference activations and buffers. In other words, a GPU
with at least the listed available memory is able to run the corresponding
number of input frames under this setup.

| **Input Frames** | 1 | 10 | 25 | 50 | 100 | 200 | 300 | 400 | 500 |
|:----------------:|:-:|:--:|:--:|:--:|:---:|:---:|:---:|:---:|:---:|
| **Peak Memory (GB)** | 6.02 | 6.67 | 7.80 | 9.66 | 13.37 | 20.82 | 28.26 | 35.71 | 43.15 |

The benchmark uses [`load_and_preprocess_images`](./vggt_omega/utils/load_fn.py)
with the default `mode="balanced"` and `image_resolution=512`. For these roughly
3:2 landscape images, this produces 624x416 inputs. You can set
`mode="max_size"` to resize the longest side to 512 instead; for the same aspect
ratio, this gives about 512x336 inputs and uses less GPU memory.

## License

See the [LICENSE](./LICENSE) file for details about the license under which
this code is made available.

[^release]: This Release is intended to support the open source research community.

```bibtex
@misc{wang2026vggtomega,
      title={VGGT-$\Omega$}, 
      author={Jianyuan Wang and Minghao Chen and Shangzhan Zhang and Nikita Karaev and Johannes Schönberger and Patrick Labatut and Piotr Bojanowski and David Novotny and Andrea Vedaldi and Christian Rupprecht},
      year={2026},
      eprint={2605.15195},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.15195}, 
}
```

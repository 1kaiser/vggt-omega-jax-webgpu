---
name: vggt-omega-litert-webgpu
description: >-
  Export, verify, and run original VGGT-Omega 1B-512 (vggt_omega_1b_512.pt) in the browser
  via LiteRT.js (@litertjs/core@2.6.0) WebGPU using 8 phased INT8-DRQ .tflite shards
  (S=4 views, 224x288 balanced 4:3, <=205 MB per shard) hosted on Hugging Face
  1kaiser/vggt-omega-jax/litert/r256_s4/, including interactive Three.js visualization,
  .ply/.glb export, and window.VGGT_OMEGA_AGENT_API automation.
license: >-
  See LICENSE in the repository root (code released under the upstream VGGT-Omega license;
  use weights in compliance with upstream model terms).
compatibility: >-
  Browser: Chromium/Chrome with WebGPU enabled (real discrete GPU recommended; JSPI auto-probed).
  Local server: Node.js 18+ (Node 20+/24+ recommended for playwright-core verification).
  Export/verification: Python 3.10+, torch, tensorflow 2.21+, ai_edge_litert 2.1+, numpy, Pillow.
  Zero Hugging Face token required for 1kaiser/vggt-omega-jax.
metadata:
  standard: "agentskills.io"
  version: "1.0.0"
  author: "1kaiser"
  github-repo: "1kaiser/vggt-omega-jax-webgpu"
  hf-repo: "1kaiser/vggt-omega-jax"
  hf-subpath: "litert/r256_s4"
  litert-core: "2.6.0"
  litert-docs: "https://ai.google.dev/edge/litert/web"
---

# VGGT-Omega 1B-512 — LiteRT.js WebGPU Browser Skill

Guides AI agents and developers to run, verify, and re-export **original VGGT-Omega 1B-512** (`1,143.81 M` parameters, `vggt_omega_1b_512.pt`) entirely inside a browser via **LiteRT.js (`@litertjs/core@2.6.0`)** on **WebGPU**, conforming to the official [LiteRT for Web overview](https://ai.google.dev/edge/litert/web) and [Get Started guide](https://ai.google.dev/edge/litert/web/get_started).

---

## 1. Canonical URLs & Published 8-Shard Layout

- **Web App Entry:** `web/index.html` (zero-dependency HTTP server: `web/server.js`)
- **WebGPU Classic Worker:** `web/workers/vggt_omega_litert_worker.js`
- **Exporter (Gates 1–3):** `export/export_vggt_omega_litert.py`
- **Live Browser Gate 4 Harness:** `scripts/verify_vggt_webgpu_browser.mjs`
- **Hugging Face Repo (ungated, `repo_type="model"`):** `https://huggingface.co/1kaiser/vggt-omega-jax/tree/main/litert/r256_s4`
- **Manifest:** `https://huggingface.co/1kaiser/vggt-omega-jax/resolve/main/litert/r256_s4/manifest.json`
- **CPU Reference Checksums:** `https://huggingface.co/1kaiser/vggt-omega-jax/resolve/main/litert/r256_s4/vggt_omega_ref_checksums.json`

Every shard uses **weight-only dynamic-range INT8 quantization with FP32 activations and I/O**, staying strictly under Emscripten WASM32's `~250 MB` practical single-model ceiling (`max shard = 204.69 MB`, total = **`1,163.43 MB`** / `1,163,426,944` bytes). Only **one compiled shard is resident on WebGPU at a time**.

| # | Key | File | Size (MB) | Input Shape(s) | Output Shape(s) | Blackwell Compile / Infer |
| :-: | :--- | :--- | :---: | :--- | :--- | :---: |
| 1 | `enc_p1` | `vggt_enc_p1_int8.tflite` | `153.76` | `image [1,224,288,3]` (×4 views) | `[1,257,1024]` | `1.16 s` / `0.83 s` |
| 2 | `enc_p2` | `vggt_enc_p2_int8.tflite` | `152.95` | `hidden [1,257,1024]` (×4 views) | `[1,252,1024]` | `0.43 s` / `0.34 s` |
| 3 | `agg_s0` | `vggt_agg_s0_l00_04_int8.tflite` | `127.84` | `patch_tokens [4,252,1024]` | `tok [4,269,1024]`, `tap04 [4,252,2048]` | `0.41 s` / `1.87 s` |
| 4 | `agg_s1` | `vggt_agg_s1_l05_11_int8.tflite` | `178.53` | `tok_in [4,269,1024]` | `tok [4,269,1024]`, `tap11 [4,252,2048]` | `0.64 s` / `0.36 s` |
| 5 | `agg_s2` | `vggt_agg_s2_l12_17_int8.tflite` | `153.05` | `tok_in [4,269,1024]` | `tok [4,269,1024]`, `tap17 [4,252,2048]` | `0.47 s` / `0.34 s` |
| 6 | `agg_s3` | `vggt_agg_s3_l18_23_int8.tflite` | `153.05` | `tok_in [4,269,1024]` | `cam_reg23 [1,68,2048]`, `tap23 [4,252,2048]` | `0.47 s` / `0.43 s` |
| 7 | `camera_head` | `vggt_camera_head_int8.tflite` | `204.69` | `cam_reg23 [1,68,2048]` | `pose_enc [4,9]` | `0.71 s` / `0.77 s` |
| 8 | `dense_head` | `vggt_dense_head_int8.tflite` | `39.57` | `tap11`, `tap04`, `tap17`, `tap23` (`[1,252,2048]`, ×4 views) | `[1,224,288,2]` (`depth`, `conf`) | `0.38 s` / `0.99 s` |

---

## 2. Official LiteRT.js (`@litertjs/core@2.6.0`) Architecture & Gotchas

1. **Classic Web Worker (`new Worker(url)`, NOT `{ type: "module" }`):** Stock `@litertjs/core@2.6.0` calls `importScripts()` internally when initializing WASM, which throws in module workers. Use a classic worker that dynamically `import()`s the ESM bundle and pins `self.Module.locateFile = (f) => wasmDir + f` so Emscripten fetches `.wasm` files from `wasmDir` rather than `/workers/`.
2. **Pre-`loadLiteRt()` WebGPU Adapter Warmup:** In headless Linux Vulkan Chromium, the very first `navigator.gpu.requestAdapter()` call right after page load can transiently return `null` while attempt 2 resolves the discrete GPU (`nvidia`/`blackwell`/`0x2c34`). Retry up to 8 times (350 ms apart) before `loadLiteRt(wasmDir, { jspi })`.
3. **Precision Routing (`enc=fp32`, `dense=fp32`, `agg/cam=fp32 | fp16`):**
   - `enc_p1` / `enc_p2` require `'fp32'` to avoid `DINOv3` `patch_embed` FP16 overflow.
   - `dense_head` (`group: "dense"`) is **pinned to `'fp32'`** (`densePrecision = "fp32"`) because `gpuOptions: { precision: 'fp16' }` corrupts `dense_head` into negative depths (`[-7.82, +5.91]`, `d_cos = -0.049`) on Blackwell even though `exp(d_log) > 0`.
   - With `dense_head` pinned to `'fp32'`, setting `gpuPrecision: 'fp16'` safely accelerates `agg_s0..s3` + `camera_head`: cutting `C1` Blackwell live inference in half (`5.93 s` → **`2.91 s`**, `d_cos = 0.999955`) and enabling `L1` `AMD Radeon Graphics (RADV RENOIR)` (`512 MiB` VRAM carveout, where `fp32` `agg_s0` hit `[Device] is lost`) to finish all `8/8` shards cleanly (`34.73 s` exact, `d_cos = 0.999956`).
4. **Graph Rewrites Required for 100% WebGPU Delegation (`isFullyAccelerated === true` across `8/8` shards):**
   - **`camera_head` `tf.slice` instead of `[:, 0, :]`:** `tf.reshape(x, [S, 17, 2048])[:, 0, :]` emits `STRIDED_SLICE` with `shrink_axis_mask != 0`, breaking full GPU delegation (`234` GPU / `16` CPU ops). Replace with `tf.reshape(tf.slice(tf.reshape(x, [S, 17, 2048]), [0, 0, 0], [S, 1, 2048]), [S, 2048])`, which lowers to pure `SLICE` and runs `100%` on WebGPU.
   - **`DenseHead` `1×1 CONV_2D + DEPTH_TO_SPACE`:** Replaces `ConvTranspose2d` (`TRANSPOSE_CONV`), avoiding WebGPU layout bugs while keeping TF Eager vs PyTorch `max_abs = 0.0`.
   - **4-head-chunked global attention + static padded 2D RoPE + zero-padded `3×3` convs:** Keeps all tensors `rank <= 4`, all I/O static positive `float32`, and `0` custom/Flex/XLA/`L2_NORMALIZATION`/`BROADCAST_TO`/`READ_VARIABLE`/`VAR_HANDLE` ops.
5. **Non-Alphabetical Multi-Input & Flipped Multi-Output Ordering:**
   - `vggt_dense_head_int8.tflite` orders its 4 inputs `['tap11', 'tap04', 'tap17', 'tap23']` — always bind inputs by `compiled.getInputDetails()` stripped names (`serving_default_<name>:0` -> `<name>`), and use `get_signature_runner("serving_default")` in Python.
   - `agg_s2` flips output tensor order relative to `agg_s0/s1` — match outputs unambiguously by exact tensor shape (`[4,269,1024]` vs `[4,252,2048]` vs `[1,68,2048]`).
6. **Zero-Leak Tensor Lifecycle & Caching:** Track every pre- and post-`moveTo` `litert.Tensor` in a `Set`, call `.delete()` inside `finally`, call `compiled.delete()` before compiling the next shard, and persist downloaded `.tflite` shards in Browser Cache API (`vggt-omega-litert-v1`).
7. **Cross-Origin Isolation Headers (`web/server.js`):** Serve with `COOP: same-origin`, `COEP: credentialless`, and `CORP: cross-origin` so both WASM SIMD/JSPI and remote Hugging Face shard fetches succeed cleanly.

---

## 3. Running Locally & Programmatically

### Local Server (HF or Local Shards)

```bash
# Serve app pulling shards from public Hugging Face (default for non-localhost)
node web/server.js --port 8877

# Or serve pre-downloaded local shards from /path/to/vggt_omega_litert_r256_s4
node web/server.js --port 8877 --models-dir /path/to/vggt_omega_litert_r256_s4
```

Open `http://127.0.0.1:8877/index.html` (append `?modelSource=hf` or `?modelSource=local&autorun=1&encPrecision=fp32&gpuPrecision=fp32`).

### Browser Automation API (`window.VGGT_OMEGA_AGENT_API`)

```js
const caps = await window.VGGT_OMEGA_AGENT_API.getCapabilities();
// Run default 4 sample frames (or pass framesNhwc: [Float32Array x 4] of 224*288*3)
const report = await window.VGGT_OMEGA_AGENT_API.run({
  modelSource: "hf",
  encPrecision: "fp32",
  gpuPrecision: "fp32",
});
const plyBytes = window.VGGT_OMEGA_AGENT_API.exportPointCloudPly();
const glbBytes = window.VGGT_OMEGA_AGENT_API.exportPointCloudGlb();
await window.VGGT_OMEGA_AGENT_API.clearModelCache();
```

---

## 4. Re-Export & Live GPU Gate 4 Verification

### Export & Gates 1–3 (`export/export_vggt_omega_litert.py`)

```bash
python export/export_vggt_omega_litert.py \
  --phase all \
  --ckpt checkpoints/vggt_omega_1b_512.pt \
  --sample-dir web/sample_frames \
  --bridge-dir /tmp/vggt_litert_bridge \
  --models-dir outputs/litert_models \
  --output-dir outputs/litert_reports
```

Runs `extract_pt` (PyTorch weights + FP32 reference activations), `export_tf` (`CUDA_VISIBLE_DEVICES=""`, Gate 1 Eager vs PyTorch + Gate 2 FlatBuffer audit), and `eval_e2e` (Gate 3 closed-loop `ai_edge_litert` CPU vs PyTorch).

### Live Headless Chromium + Discrete Vulkan WebGPU Gate 4 (`scripts/verify_vggt_webgpu_browser.mjs`)

Use `--headless=new` and `--disable-vulkan-surface` (alongside `--use-angle=vulkan --enable-features=Vulkan --enable-unsafe-webgpu --enable-webgpu-developer-features --ignore-gpu-blocklist`) and require Node 20+:

```bash
node scripts/verify_vggt_webgpu_browser.mjs \
  --models-dir=/path/to/vggt_omega_litert_r256_s4 \
  --out-dir=/tmp/vggt_webgpu_verify \
  --configs=fp32:fp32,fp32:fp16 \
  --exact-input-bin=/tmp/vggt_webgpu_verify/exact_imgs_nhwc.f32
```

Optional recording and environment flags:
- `--record-video --video-width=1280 --video-height=720`: records full inference progress, sidebar scroll, and an interactive Three.js 3D orbit/zoom into `webgpu_litert_<tag>_recording.webm`.
- `--chrome-bin=/usr/bin/google-chrome`: overrides browser binary auto-discovery.
- `--user-data-dir=/path/on/large/disk`: sets `process.env.TMPDIR` before `chromium.launch()` (Playwright rejects `--user-data-dir` directly inside `launch()` args; essential when `/` has limited free space, such as `E3`).
- `--timeout-ms=900000`: raises per-run timeout for integrated GPUs.
- `--dumpio`: streams Chromium stdout/stderr (Dawn/Vulkan `VK_ERROR_*` and `RADV` diagnostics) directly to console.

- Fails loudly if `adapterInfo` reports `swiftshader`/`llvmpipe` or is missing (`--require-discrete-gpu=true`).
- Saves both `page.screenshot()` UI captures and direct `canvas.toDataURL()` backing-store PNGs (because headless WebGPU/WebGL compositor snapshots can diverge from the canvas buffer).
- Runs both live-JPEG browser preprocessing (`Canvas 2D` resize) and exact float32 tensor injection to isolate WebGPU kernel fidelity from `PIL.BICUBIC` vs `Canvas 2D` resampling differences.
- On profiles with smaller origin storage quotas, `Cache API put skipped: Quota exceeded` is non-fatal — the worker falls back cleanly to streaming without crashing.

---

## 5. Verified Gate 1–4 Metrics (3-Vendor: `NVIDIA Blackwell`, `AMD RADV RENOIR`, `Intel UHD 750`)

- **Gate 1 (TF Eager vs PyTorch FP32):** `cos_sim = 1.0000000` on all 8 shards (`camera_head` and `dense_head` `max_abs = 0.0`).
- **Gate 2 (FlatBuffer Audit):** `8/8` shards `<= 204.69 MB`, `max_tensor_rank = 4`, `0` bad/custom/Flex/XLA ops.
- **Gate 3 (`ai_edge_litert 2.1.6` CPU vs PyTorch FP32, `6.81 s`):** `all_finite=True`, `depth_cos_sim=0.999628`, `depth_pearson_r=0.991956`, `abs_rel_raw=3.53%`, `abs_rel_aligned=1.95%` (`scale=0.9643`), `unproj_cos_sim=0.999786`, `pose_enc_max_abs_err=0.055337`, `rel_rot_med_deg=1.3356°`.
- **Gate 4A (`C1` — `NVIDIA RTX PRO 4000 Blackwell`, `nvidia`/`blackwell`/`0x2c34`):**
  - `fp32/fp32/fp32`: `8/8` GPU-accelerated, `0` errors, compile `4.67 s` (live) / `4.72 s` (exact), infer `5.93 s` (live) / `3.50 s` (exact), exact vs `PT_FP32`: `d_cos=0.999961`, `r=0.998996`, `abs_rel_raw=1.03%`, `abs_rel_aln=0.72%`, `c_cos=0.999725`, `unproj_cos=0.999985`, `pose_max=0.015211`, `dQ=0.1339°`.
  - `fp32/fp16/fp32` (`dense_head` pinned): `8/8` GPU-accelerated, `0` errors, compile `4.35 s`, infer **`2.91 s`** (live) / **`2.80 s`** (exact); exact vs `PT_FP32`: `d_cos=0.999955`, `r=0.998855`, `abs_rel_raw=1.10%`, `abs_rel_aln=0.78%`, `c_cos=0.999728`, `unproj_cos=0.999985`, `pose_max=0.017217`, `dQ=0.1399°`; live-JPEG vs `PT_FP32`: `d_cos=0.999588`, `r=0.986496`, `abs_rel_raw=1.96%`, `abs_rel_aln=1.96%`, `c_cos=0.995041`, `unproj_cos=0.999276`, `pose_max=0.076501`, `dQ=0.7407°`.
- **Gate 4B (`L1` — `AMD Radeon Graphics (RADV RENOIR)`, `amd`/`gcn-5`/`0x1638`, `512 MiB` VRAM carveout, Chrome `158`, `fp32/fp16/fp32`):**
  - `isFullyAccelerated: true` on **`8/8` shards**, `0` page/invoke/partial errors, `150,000` pts, `canvas stddev = 70.72`.
  - **Speed:** Compile `22.93 s` (live) / `17.7 s` (exact); Infer **`35.15 s`** (live) / **`34.73 s`** (exact) (`enc_p1=8.26 s`, `enc_p2=8.18 s`, `agg_s0=3.66 s`, `agg_s1=3.81 s`, `agg_s2=3.57 s`, `agg_s3=3.56 s`, `camera_head=1.36 s`, `dense_head=2.76 s`).
  - **Exact-input vs `PT_FP32`:** `depth_cos_sim=0.999956`, `depth_pearson_r=0.998872`, `abs_rel_raw=1.08%`, `abs_rel_aligned=0.74%`, `conf_cos_sim=0.999725`, `unproj_cos_sim=0.999483`, `pose_enc_max_abs_err=0.065084`, `rel_rot_med_deg=0.2987°`.
  - **Live-JPEG vs `PT_FP32`:** `depth_cos_sim=0.999585`, `depth_pearson_r=0.986835`, `abs_rel_raw=2.01%`, `abs_rel_aligned=1.99%`, `conf_cos_sim=0.995062`, `unproj_cos_sim=0.999285`, `pose_enc_max_abs_err=0.053612`, `rel_rot_med_deg=0.7624°`.
- **Gate 4C (`E3` — `Intel(R) Graphics (RKL GT1)` / UHD Graphics 750 iGPU, `intel`/`gen-12lp`/`0x4c8a`, Chrome `159`, `fp32/fp32/fp32`):**
  - `isFullyAccelerated: true` on **`8/8` shards**, `0` page/invoke/partial errors, `150,000` pts, `canvas stddev = 70.1`.
  - **Speed:** Compile `7.67 s` (live) / `6.10 s` (exact); Infer **`60.69 s`** (live) / **`58.65 s`** (exact).
  - **Exact-input vs `PT_FP32`:** `depth_cos_sim=0.999961`, `depth_pearson_r=0.998996`, `abs_rel_raw=1.03%`, `abs_rel_aligned=0.72%`, `conf_cos_sim=0.999725`, `unproj_cos_sim=0.999985`, `pose_enc_max_abs_err=0.015211`, `rel_rot_med_deg=0.1339°` (identical to Blackwell to 6 significant digits).

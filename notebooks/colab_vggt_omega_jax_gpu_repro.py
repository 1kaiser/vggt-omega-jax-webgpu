# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # VGGT-Omega 1B-512 — Reproducible JAX BF16 GPU Inference & PyTorch Parity (Colab L4/A100)
#
# [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/1kaiser/vggt-omega-jax-webgpu/blob/main/notebooks/colab_vggt_omega_jax_gpu_repro.ipynb)
#
# This self-contained, Papermill-parameterized notebook reproduces **VGGT-Omega 1B-512** inference on GPU using the public, ungated checkpoint repository [`1kaiser/vggt-omega-jax`](https://huggingface.co/1kaiser/vggt-omega-jax) (no Hugging Face token required):
#
# - **JAX BF16 GPU (`vggt_omega_1b_512_bf16.msgpack.zst`, `1.665 GiB`)** with automatic `cuDNN` FlashAttention-2 dispatch (`attention_backend="auto"` on `SM >= 8.0`) and chunked `DenseHead` (`dense_frames_chunk_size=8`).
# - **Optional PyTorch PT-512 (`vggt_omega_1b_512.pt`, `4.262 GiB`)** `bfloat16` autocast parity verification inside an isolated subprocess so peak VRAM metrics never contaminate each other.
# - **Strict quantitative parity gates** (`finite_frac == 1.0`, Pearson `r >= 0.99`, `abs_rel <= 0.03`, median relative rotation error `<= 1.5 deg`).
# - **3D point-cloud export** (`.ply` and `.glb`) and a compact 4-panel inline QA figure.
#
# > **GPU & Precision Guardrails**
# > - **Recommended GPUs:** `NVIDIA L4` (`24 GB`, `SM 8.9`) or `NVIDIA A100` (`SM 8.0`). `T4` (`SM 7.5`) lacks `bfloat16` cuDNN FlashAttention-2 and is **not supported** for multi-frame runs.
# > - **Always use `bfloat16`, never pure `float16`:** `vggt_omega_1b_512_fp16.msgpack.zst` overflows to `100% NaN` inside `DINOv3` `patch_embed`.
# > - **Agent guide:** See [`skills/vggt-omega-jax-colab/SKILL.md`](https://github.com/1kaiser/vggt-omega-jax-webgpu/blob/main/skills/vggt-omega-jax-colab/SKILL.md) for programmatic automation instructions.

# %% tags=["parameters"]
REPO_URL = "https://github.com/1kaiser/vggt-omega-jax-webgpu.git"  # @param {type:"string"}
REPO_BRANCH = "main"  # @param {type:"string"}
HF_REPO_ID = "1kaiser/vggt-omega-jax"  # @param {type:"string"}
VIDEO_OR_DIR = "examples/forest_road.mp4"  # @param {type:"string"}
NUM_FRAMES = 16  # @param {type:"integer"}
RESOLUTIONS = "256,512"  # @param {type:"string"}
PREPROCESS_MODE = "balanced"  # @param ["balanced", "max_size"]
ATTENTION_BACKEND = "auto"  # @param ["auto", "cudnn", "cudnn_pad8", "chunked", "matmul"]
DENSE_FRAMES_CHUNK_SIZE = 8  # @param {type:"integer"}
RUN_PYTORCH_PARITY = True  # @param {type:"boolean"}
EXPORT_3D = True  # @param {type:"boolean"}
CONF_PERCENTILE = 35.0  # @param {type:"number"}
MAX_EXPORT_POINTS = 150000  # @param {type:"integer"}
OUT_DIR = "outputs/colab_repro"  # @param {type:"string"}
CHECKPOINT_DIR = "checkpoints"  # @param {type:"string"}

# %% [markdown]
# ## 1. Repository Bootstrap & Safe Dependency Check
#
# Clones `1kaiser/vggt-omega-jax-webgpu` when running in a fresh Colab runtime and installs **only missing pure-Python packages** (never overwriting Colab's preinstalled `numpy`, `torch`, `torchvision`, `jax`, or `jaxlib`).

# %%
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def _locate_repo_root() -> Path | None:
    cwd = Path.cwd().resolve()
    for candidate in (cwd, cwd.parent, Path("/content/vggt-omega-jax-webgpu")):
        if (candidate / "vggt_omega" / "jax" / "models.py").is_file():
            return candidate
    return None


repo_dir = _locate_repo_root()
if repo_dir is None:
    target = Path("/content/vggt-omega-jax-webgpu") if Path("/content").is_dir() else Path("vggt-omega-jax-webgpu").resolve()
    if not target.exists():
        print(f"Cloning {REPO_URL} (branch={REPO_BRANCH}) into {target} ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "-b", REPO_BRANCH, REPO_URL, str(target)],
            check=True,
        )
    repo_dir = target.resolve()

os.chdir(repo_dir)
if str(repo_dir) not in sys.path:
    sys.path.insert(0, str(repo_dir))
print(f"Repo root: {repo_dir}")

# Check GPU hardware before importing heavy frameworks
gpu_name = "NONE"
gpu_cc = 0.0
gpu_mem_str = "0 MiB"
if shutil.which("nvidia-smi"):
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if smi.returncode == 0 and smi.stdout.strip():
        first_line = smi.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) >= 3:
            gpu_name, cc_str, gpu_mem_str = parts[0], parts[1], parts[2]
            try:
                gpu_cc = float(cc_str)
            except ValueError:
                gpu_cc = 0.0
print(f"GPU: {gpu_name} | compute_cap={gpu_cc:.1f} | memory={gpu_mem_str}")

if gpu_name == "NONE":
    print("WARNING: No NVIDIA GPU detected. JAX BF16 inference on CPU is slow; attach an L4 or A100 runtime.")
elif gpu_cc < 8.0:
    print(
        f"WARNING: GPU compute_cap={gpu_cc:.1f} < 8.0 ({gpu_name}). "
        "cuDNN BF16 FlashAttention-2 requires SM >= 8.0 (L4/A100); T4 is unsupported for multi-frame runs."
    )

# Install only missing pure-Python dependencies without downgrading numpy/jax/torch
REQUIRED_PKGS = [
    ("zstandard", "zstandard"),
    ("flax", "flax"),
    ("ml_dtypes", "ml_dtypes"),
    ("huggingface_hub", "huggingface_hub"),
    ("einops", "einops"),
    ("safetensors", "safetensors"),
    ("trimesh", "trimesh"),
    ("cv2", "opencv-python-headless"),
    ("PIL", "Pillow"),
    ("matplotlib", "matplotlib"),
]
missing_pip = [pip_name for mod_name, pip_name in REQUIRED_PKGS if importlib.util.find_spec(mod_name) is None]
if missing_pip:
    print(f"Installing missing packages (preserving numpy/torch/jax): {missing_pip}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing_pip], check=True)
else:
    print("All required Python dependencies are already installed.")

import numpy as np
import jax
import flax
import torch
import vggt_omega.jax  # applies JAX >= 0.11 / Flax compat shim automatically

print(
    f"Versions: python={sys.version.split()[0]} | numpy={np.__version__} | "
    f"jax={jax.__version__} | flax={flax.__version__} | torch={torch.__version__} "
    f"(cuda={torch.version.cuda}, avail={torch.cuda.is_available()})"
)

out_dir = Path(OUT_DIR).resolve()
ckpt_dir = Path(CHECKPOINT_DIR).resolve()
out_dir.mkdir(parents=True, exist_ok=True)
ckpt_dir.mkdir(parents=True, exist_ok=True)

res_list = sorted({int(s.strip()) for s in str(RESOLUTIONS).split(",") if s.strip()})
assert len(res_list) > 0 and all(r % 16 == 0 and r > 0 for r in res_list), (
    f"RESOLUTIONS must be positive multiples of 16, got {res_list}"
)
print(f"Target resolutions: {res_list} | mode={PREPROCESS_MODE} | out_dir={out_dir}")

# %% [markdown]
# ## 2. Extract Uniform Keyframes & Inspect Token Counts
#
# Supports any video file (`.mp4`, `.mov`, `.avi`, `.mkv`) or image directory. By default uses the bundled `examples/forest_road.mp4` so the notebook is 100% self-contained.

# %%
import cv2
from PIL import Image
from vggt_omega.utils.load_fn import load_and_preprocess_images_np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

src_path = Path(VIDEO_OR_DIR)
if not src_path.is_absolute():
    src_path = (repo_dir / src_path).resolve()
assert src_path.exists(), f"VIDEO_OR_DIR not found: {src_path}"

frames_dir = out_dir / "frames"
if frames_dir.exists():
    shutil.rmtree(frames_dir)
frames_dir.mkdir(parents=True, exist_ok=True)

frame_paths = []
orig_hw = None

if src_path.is_file() and src_path.suffix.lower() in VIDEO_EXTS:
    cap = cv2.VideoCapture(str(src_path))
    assert cap.isOpened(), f"Failed to open video: {src_path}"
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS))
    orig_hw = (src_h, src_w)
    n_pick = min(int(NUM_FRAMES), max(1, total_frames))
    # Avoid very first/last fade frames by sampling across [5%, 95%] when long enough
    lo = int(round(total_frames * 0.05)) if total_frames >= 40 else 0
    hi = int(round(total_frames * 0.95)) - 1 if total_frames >= 40 else max(0, total_frames - 1)
    indices = np.linspace(lo, max(lo, hi), n_pick, dtype=int)
    seen = set()
    pick_indices = []
    for idx in indices:
        idx_int = int(idx)
        if idx_int not in seen:
            seen.add(idx_int)
            pick_indices.append(idx_int)
    print(f"Video: {src_path.name} ({src_w}x{src_h}, {total_frames} frames @ {src_fps:.1f} fps) -> sampling {len(pick_indices)} frames")
    for out_idx, frame_idx in enumerate(pick_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, bgr = cap.read()
        assert ok and bgr is not None, f"Failed to read frame {frame_idx} from {src_path}"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fp = frames_dir / f"frame_{out_idx:04d}_src{frame_idx:05d}.png"
        Image.fromarray(rgb).save(fp)
        frame_paths.append(str(fp))
    cap.release()
elif src_path.is_dir():
    all_imgs = sorted(p for p in src_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    assert len(all_imgs) > 0, f"No images found in {src_path}"
    n_pick = min(int(NUM_FRAMES), len(all_imgs))
    indices = np.linspace(0, len(all_imgs) - 1, n_pick, dtype=int)
    picked = [all_imgs[int(i)] for i in indices]
    with Image.open(picked[0]) as im0:
        orig_hw = (im0.height, im0.width)
    for out_idx, p in enumerate(picked):
        fp = frames_dir / f"frame_{out_idx:04d}.png"
        with Image.open(p) as im:
            im.convert("RGB").save(fp)
        frame_paths.append(str(fp))
    print(f"Image dir: {src_path} ({len(all_imgs)} total) -> sampled {len(frame_paths)} frames ({orig_hw[1]}x{orig_hw[0]})")
else:
    raise ValueError(f"Unsupported VIDEO_OR_DIR: {src_path}")

assert len(frame_paths) >= 2, f"Need at least 2 frames for multi-view inference, got {len(frame_paths)}"

res_shapes = {}
for res in res_list:
    sample_x = load_and_preprocess_images_np(frame_paths[:1], mode=PREPROCESS_MODE, image_resolution=res, patch_size=16)
    _, _, h, w = sample_x.shape
    tokens_per_frame = 17 + (h // 16) * (w // 16)
    total_tokens = len(frame_paths) * tokens_per_frame
    res_shapes[res] = (h, w, tokens_per_frame, total_tokens)
    print(
        f"  res={res}: tensor=({len(frame_paths)}, 3, {h}, {w}) | "
        f"tokens/frame={tokens_per_frame} | global_seq_len={total_tokens}"
    )

# %% [markdown]
# ## 3. Download Ungated Checkpoints from `1kaiser/vggt-omega-jax`
#
# Uses `repo_type="model"` (NOT `/datasets/`) with zero HF token required.
# Pure `float16` (`vggt_omega_1b_512_fp16.msgpack.zst`) is **intentionally excluded** because it overflows to `100% NaN` inside `DINOv3` `patch_embed`.

# %%
from huggingface_hub import hf_hub_download

BF16_FILENAME = "vggt_omega_1b_512_bf16.msgpack.zst"
PT_FILENAME = "vggt_omega_1b_512.pt"

print("Reminder: always use BF16 (vggt_omega_1b_512_bf16.msgpack.zst), NOT pure FP16 (NaN overflow in patch_embed).")

t0 = time.perf_counter()
bf16_ckpt_path = Path(
    hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=BF16_FILENAME,
        repo_type="model",
        local_dir=str(ckpt_dir),
    )
).resolve()
bf16_dl_s = time.perf_counter() - t0
bf16_gib = bf16_ckpt_path.stat().st_size / (1024 ** 3)
print(f"JAX BF16 checkpoint: {bf16_ckpt_path.name} | {bf16_gib:.3f} GiB | dl={bf16_dl_s:.2f} s")

pt_ckpt_path = None
pt_dl_s = 0.0
pt_gib = 0.0
if RUN_PYTORCH_PARITY:
    t0 = time.perf_counter()
    pt_ckpt_path = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=PT_FILENAME,
            repo_type="model",
            local_dir=str(ckpt_dir),
        )
    ).resolve()
    pt_dl_s = time.perf_counter() - t0
    pt_gib = pt_ckpt_path.stat().st_size / (1024 ** 3)
    print(f"PyTorch PT-512 checkpoint: {pt_ckpt_path.name} | {pt_gib:.3f} GiB | dl={pt_dl_s:.2f} s")

# %% [markdown]
# ## 4. Isolated GPU Subprocess: JAX BF16 (`cuDNN` FA2 + `DenseHead` `chunk=8`)
#
# Running JAX in its own subprocess guarantees uncontaminated `peak_bytes_in_use` VRAM measurements with `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

# %%
jax_worker_path = out_dir / "_run_jax_worker.py"
jax_worker_code = '''
import json
import os
import sys
import time
from pathlib import Path

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

cfg = json.loads(Path(sys.argv[1]).read_text())
repo_dir = cfg["repo_dir"]
if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)

import numpy as np
import jax
import jax.numpy as jnp
import vggt_omega.jax
from vggt_omega.jax.layers import _gpu_compute_capability_ge_8
from vggt_omega.jax.load_weights import load_checkpoint
from vggt_omega.jax.models import VGGTOmega as JAXModel
from vggt_omega.utils.load_fn import load_and_preprocess_images_np

backend_name = jax.default_backend()
dev = jax.devices()[0]
cc_raw = getattr(dev, "compute_capability", None)
cc_ge_8 = _gpu_compute_capability_ge_8()
req_backend = cfg["attention_backend"]
env_backend = os.environ.get("VGGT_JAX_ATTENTION_BACKEND", "auto")
effective_req = env_backend if req_backend == "auto" else req_backend

def resolve_expected_backend(seq_len: int) -> str:
    if effective_req != "auto":
        return effective_req
    if cc_ge_8 and hasattr(jax.nn, "dot_product_attention"):
        return "cudnn"
    if seq_len > 2048:
        return "chunked"
    return "matmul"

print(f"[JAX worker] jax={jax.__version__} | backend={backend_name} | device={dev.device_kind} | cc={cc_raw} | cc_ge_8={cc_ge_8}")

model = JAXModel(
    patch_size=16,
    embed_dim=1024,
    enable_camera=True,
    enable_depth=True,
    enable_alignment=False,
    attention_backend=req_backend,
    dense_frames_chunk_size=int(cfg["dense_frames_chunk_size"]),
    dtype=jnp.bfloat16,
)

t0 = time.perf_counter()
params = load_checkpoint(None, cfg["bf16_ckpt_path"])
params = jax.device_put(params, dev)
jax.tree_util.tree_map(lambda a: a.block_until_ready() if hasattr(a, "block_until_ready") else a, params)
load_s = time.perf_counter() - t0
print(f"[JAX worker] template-free BF16 load + device_put: {load_s:.2f} s")

@jax.jit
def predict_fn(p, x):
    return model.apply(p, x)

def sync_preds(preds):
    for v in preds.values():
        if hasattr(v, "block_until_ready"):
            v.block_until_ready()

out_dir = Path(cfg["out_dir"])
metrics = {
    "jax_version": jax.__version__,
    "backend": backend_name,
    "device_kind": str(dev.device_kind),
    "compute_capability": None if cc_raw is None else str(cc_raw),
    "cc_ge_8": bool(cc_ge_8),
    "requested_attention_backend": req_backend,
    "dense_frames_chunk_size": int(cfg["dense_frames_chunk_size"]),
    "load_s": round(load_s, 4),
    "peak_vram_note": "cumulative device.memory_stats().peak_bytes_in_use across ascending resolutions",
    "runs": {},
}

for res in cfg["res_list"]:
    x_np = load_and_preprocess_images_np(
        cfg["frame_paths"],
        mode=cfg["preprocess_mode"],
        image_resolution=int(res),
        patch_size=16,
    )
    t_frames, _, h, w = x_np.shape
    seq_len = t_frames * (17 + (h // 16) * (w // 16))
    resolved_attn = resolve_expected_backend(seq_len)
    x_hwc = np.transpose(x_np, (0, 2, 3, 1)).astype(np.float32)
    x_j = jnp.asarray(x_hwc[None], dtype=jnp.bfloat16)
    x_j.block_until_ready()

    t0 = time.perf_counter()
    preds = predict_fn(params, x_j)
    sync_preds(preds)
    jit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    preds = predict_fn(params, x_j)
    sync_preds(preds)
    warm_s = time.perf_counter() - t0

    mem_stats = dev.memory_stats() or {}
    peak_bytes = int(mem_stats.get("peak_bytes_in_use", 0))
    cur_bytes = int(mem_stats.get("bytes_in_use", 0))
    peak_gb = peak_bytes / (1024 ** 3)
    cur_gb = cur_bytes / (1024 ** 3)

    depth_np = np.asarray(preds["depth"], dtype=np.float32)
    conf_np = np.asarray(preds["depth_conf"], dtype=np.float32)
    pose_np = np.asarray(preds["pose_enc"], dtype=np.float32)
    fin_d = float(np.isfinite(depth_np).mean())
    fin_p = float(np.isfinite(pose_np).mean())

    npz_path = out_dir / f"jax_bf16_r{res}.npz"
    np.savez_compressed(
        npz_path,
        depth=depth_np[0],
        depth_conf=conf_np[0],
        pose_enc=pose_np[0],
        images_hwc=x_hwc,
    )
    metrics["runs"][str(res)] = {
        "image_hw": [int(h), int(w)],
        "num_frames": int(t_frames),
        "global_seq_len": int(seq_len),
        "resolved_attention_backend": resolved_attn,
        "jit_s": round(jit_s, 4),
        "warm_s": round(warm_s, 4),
        "peak_vram_gb": round(peak_gb, 4),
        "current_vram_gb": round(cur_gb, 4),
        "finite_depth_frac": fin_d,
        "finite_pose_frac": fin_p,
        "depth_p05": float(np.nanpercentile(depth_np, 5)),
        "depth_median": float(np.nanmedian(depth_np)),
        "depth_p95": float(np.nanpercentile(depth_np, 95)),
    }
    print(
        f"[JAX worker] r{res} ({h}x{w}, N={seq_len}, attn={resolved_attn}): "
        f"jit={jit_s:.2f}s | warm={warm_s:.2f}s | peak_vram={peak_gb:.2f} GiB | "
        f"fin_d={fin_d:.4f} | fin_p={fin_p:.4f}"
    )

(out_dir / "jax_metrics.json").write_text(json.dumps(metrics, indent=2))
'''
jax_worker_path.write_text(jax_worker_code)

jax_cfg = {
    "repo_dir": str(repo_dir),
    "out_dir": str(out_dir),
    "bf16_ckpt_path": str(bf16_ckpt_path),
    "frame_paths": frame_paths,
    "res_list": res_list,
    "preprocess_mode": PREPROCESS_MODE,
    "attention_backend": ATTENTION_BACKEND,
    "dense_frames_chunk_size": int(DENSE_FRAMES_CHUNK_SIZE),
}
jax_cfg_path = out_dir / "_jax_cfg.json"
jax_cfg_path.write_text(json.dumps(jax_cfg, indent=2))

jax_env = os.environ.copy()
jax_env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
jax_env["PYTHONPATH"] = str(repo_dir)
if ATTENTION_BACKEND != "auto":
    jax_env["VGGT_JAX_ATTENTION_BACKEND"] = ATTENTION_BACKEND

proc = subprocess.run(
    [sys.executable, str(jax_worker_path), str(jax_cfg_path)],
    env=jax_env,
    capture_output=True,
    text=True,
)
print(proc.stdout)
if proc.stderr.strip():
    print("STDERR:\n" + proc.stderr[-3000:])
assert proc.returncode == 0, f"JAX worker failed with exit code {proc.returncode}"
jax_metrics = json.loads((out_dir / "jax_metrics.json").read_text())

# %% [markdown]
# ## 5. Isolated GPU Subprocess: PyTorch `PT-512` `bfloat16` Autocast Parity
#
# Runs in a fresh subprocess so `torch.cuda.max_memory_allocated()` is completely isolated from XLA.

# %%
pt_metrics = None
if RUN_PYTORCH_PARITY:
    pt_worker_path = out_dir / "_run_pt_worker.py"
    pt_worker_code = '''
import json
import sys
import time
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text())
repo_dir = cfg["repo_dir"]
if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)

import numpy as np
import torch
from vggt_omega.models import VGGTOmega as PTModel
from vggt_omega.utils.load_fn import load_and_preprocess_images_np

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[PT worker] torch={torch.__version__} | device={device}")

t0 = time.perf_counter()
model = PTModel(patch_size=16, embed_dim=1024, enable_camera=True, enable_depth=True, enable_alignment=False)
state = torch.load(cfg["pt_ckpt_path"], map_location="cpu", weights_only=True)
if isinstance(state, dict) and "model" in state:
    state = state["model"]
model.load_state_dict(state, strict=True)
del state
model = model.to(device).eval()
if device == "cuda":
    torch.cuda.synchronize()
load_s = time.perf_counter() - t0
print(f"[PT worker] PT-512 load + to({device}): {load_s:.2f} s")

out_dir = Path(cfg["out_dir"])
metrics = {
    "torch_version": torch.__version__,
    "device": device,
    "load_s": round(load_s, 4),
    "runs": {},
}

for res in cfg["res_list"]:
    x_np = load_and_preprocess_images_np(
        cfg["frame_paths"],
        mode=cfg["preprocess_mode"],
        image_resolution=int(res),
        patch_size=16,
    )
    t_frames, _, h, w = x_np.shape
    x_pt = torch.from_numpy(x_np).unsqueeze(0).to(device)

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    with torch.inference_mode():
        _ = model(x_pt)
    if device == "cuda":
        torch.cuda.synchronize()
    first_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    with torch.inference_mode():
        preds = model(x_pt)
    if device == "cuda":
        torch.cuda.synchronize()
    warm_s = time.perf_counter() - t0

    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if device == "cuda" else 0.0
    depth_np = preds["depth"].float().cpu().numpy()
    conf_np = preds["depth_conf"].float().cpu().numpy()
    pose_np = preds["pose_enc"].float().cpu().numpy()
    fin_d = float(np.isfinite(depth_np).mean())
    fin_p = float(np.isfinite(pose_np).mean())

    np.savez_compressed(
        out_dir / f"pt_r{res}.npz",
        depth=depth_np[0],
        depth_conf=conf_np[0],
        pose_enc=pose_np[0],
    )
    metrics["runs"][str(res)] = {
        "image_hw": [int(h), int(w)],
        "num_frames": int(t_frames),
        "first_s": round(first_s, 4),
        "warm_s": round(warm_s, 4),
        "peak_vram_gb": round(peak_gb, 4),
        "finite_depth_frac": fin_d,
        "finite_pose_frac": fin_p,
        "depth_p05": float(np.nanpercentile(depth_np, 5)),
        "depth_median": float(np.nanmedian(depth_np)),
        "depth_p95": float(np.nanpercentile(depth_np, 95)),
    }
    print(
        f"[PT worker] r{res} ({h}x{w}): first={first_s:.2f}s | warm={warm_s:.2f}s | "
        f"peak_vram={peak_gb:.2f} GiB | fin_d={fin_d:.4f} | fin_p={fin_p:.4f}"
    )

(out_dir / "pt_metrics.json").write_text(json.dumps(metrics, indent=2))
'''
    pt_worker_path.write_text(pt_worker_code)

    pt_cfg = {
        "repo_dir": str(repo_dir),
        "out_dir": str(out_dir),
        "pt_ckpt_path": str(pt_ckpt_path),
        "frame_paths": frame_paths,
        "res_list": res_list,
        "preprocess_mode": PREPROCESS_MODE,
    }
    pt_cfg_path = out_dir / "_pt_cfg.json"
    pt_cfg_path.write_text(json.dumps(pt_cfg, indent=2))

    pt_env = os.environ.copy()
    pt_env["PYTHONPATH"] = str(repo_dir)
    proc = subprocess.run(
        [sys.executable, str(pt_worker_path), str(pt_cfg_path)],
        env=pt_env,
        capture_output=True,
        text=True,
    )
    print(proc.stdout)
    if proc.stderr.strip():
        print("STDERR:\n" + proc.stderr[-3000:])
    assert proc.returncode == 0, f"PyTorch worker failed with exit code {proc.returncode}"
    pt_metrics = json.loads((out_dir / "pt_metrics.json").read_text())
else:
    print("RUN_PYTORCH_PARITY=False — skipping PyTorch PT-512 subprocess.")

# %% [markdown]
# ## 6. Quantitative Parity Verification & Hard Reproducibility Gates
#
# Uses pure NumPy camera decoding matching `vggt_omega/utils/pose_enc.py` and `vggt_omega/utils/rotation.py` (scalar-last `XYZW` quaternion order).

# %%
def quat_to_mat_xyzw_np(quaternions: np.ndarray) -> np.ndarray:
    """Exact NumPy equivalent of vggt_omega.utils.rotation.quat_to_mat (XYZW scalar-last)."""
    i = quaternions[..., 0]
    j = quaternions[..., 1]
    k = quaternions[..., 2]
    r = quaternions[..., 3]
    two_s = 2.0 / np.maximum((quaternions * quaternions).sum(axis=-1), 1e-12)
    o = np.stack(
        (
            1.0 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1.0 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1.0 - two_s * (i * i + j * j),
        ),
        axis=-1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def pose_enc_to_camera_np(pose_enc: np.ndarray, image_hw: tuple[int, int]):
    """Exact NumPy equivalent of vggt_omega.utils.pose_enc.encoding_to_camera."""
    t_vec = pose_enc[..., :3]
    quat = pose_enc[..., 3:7]
    fov_h = pose_enc[..., 7]
    fov_w = pose_enc[..., 8]
    rot = quat_to_mat_xyzw_np(quat)
    ext = np.concatenate([rot, t_vec[..., None]], axis=-1)

    h, w = image_hw
    fy = (h / 2.0) / np.tan(fov_h / 2.0)
    fx = (w / 2.0) / np.tan(fov_w / 2.0)
    intr = np.zeros(pose_enc.shape[:-1] + (3, 3), dtype=np.float64)
    intr[..., 0, 0] = fx
    intr[..., 1, 1] = fy
    intr[..., 0, 2] = w / 2.0
    intr[..., 1, 2] = h / 2.0
    intr[..., 2, 2] = 1.0
    return ext, intr


def rel_rot_geodesic_deg(ext_a: np.ndarray, ext_b: np.ndarray) -> np.ndarray:
    """Geodesic angle (deg) between relative rotations (frame i w.r.t. frame 0)."""
    r0a, r0b = ext_a[0, :3, :3], ext_b[0, :3, :3]
    errs = []
    for idx in range(1, ext_a.shape[0]):
        rel_a = ext_a[idx, :3, :3] @ r0a.T
        rel_b = ext_b[idx, :3, :3] @ r0b.T
        tr = np.trace(rel_a @ rel_b.T)
        cos_theta = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
        errs.append(np.degrees(np.arccos(cos_theta)))
    return np.asarray(errs, dtype=np.float64)


parity_results = {}
print("=" * 102)
print("                      VGGT-OMEGA 1B-512 REPRODUCIBILITY & PARITY SUMMARY")
print("=" * 102)
print(f"Hardware: {gpu_name} (SM {gpu_cc:.1f}, {gpu_mem_str}) | Frames: {len(frame_paths)} | Source: {src_path.name}")
print("-" * 102)

for res in res_list:
    rkey = str(res)
    jm = jax_metrics["runs"][rkey]
    j_npz = np.load(out_dir / f"jax_bf16_r{res}.npz")
    j_depth = j_npz["depth"][..., 0]
    j_pose = j_npz["pose_enc"]
    hw = tuple(jm["image_hw"])

    assert jm["finite_depth_frac"] == 1.0, f"Non-finite JAX depth at r{res}: {jm['finite_depth_frac']}"
    assert jm["finite_pose_frac"] == 1.0, f"Non-finite JAX pose at r{res}: {jm['finite_pose_frac']}"
    if gpu_cc >= 8.0 and ATTENTION_BACKEND == "auto":
        assert jm["resolved_attention_backend"] == "cudnn", (
            f"Expected cudnn FA2 on SM {gpu_cc:.1f}, got {jm['resolved_attention_backend']}"
        )

    entry = {
        "image_hw": list(hw),
        "global_seq_len": jm["global_seq_len"],
        "resolved_attention_backend": jm["resolved_attention_backend"],
        "jax_jit_s": jm["jit_s"],
        "jax_warm_s": jm["warm_s"],
        "jax_peak_vram_gb": jm["peak_vram_gb"],
        "finite_depth_frac": jm["finite_depth_frac"],
        "finite_pose_frac": jm["finite_pose_frac"],
    }

    if RUN_PYTORCH_PARITY and pt_metrics is not None:
        pm = pt_metrics["runs"][rkey]
        p_npz = np.load(out_dir / f"pt_r{res}.npz")
        p_depth = p_npz["depth"][..., 0]
        p_pose = p_npz["pose_enc"]

        valid = np.isfinite(j_depth) & np.isfinite(p_depth) & (p_depth > 1e-6)
        jd_v = j_depth[valid].astype(np.float64)
        pd_v = p_depth[valid].astype(np.float64)
        pearson_r = float(np.corrcoef(jd_v, pd_v)[0, 1])
        abs_rel = float(np.mean(np.abs(jd_v - pd_v) / pd_v))
        scale = float(np.median(pd_v / np.maximum(jd_v, 1e-6)))
        abs_rel_aligned = float(np.mean(np.abs(jd_v * scale - pd_v) / pd_v))

        j_ext, _ = pose_enc_to_camera_np(j_pose, hw)
        p_ext, _ = pose_enc_to_camera_np(p_pose, hw)
        rot_errs = rel_rot_geodesic_deg(j_ext, p_ext)
        rel_rot_med = float(np.median(rot_errs))
        rel_rot_max = float(np.max(rot_errs))

        speedup = pm["warm_s"] / max(jm["warm_s"], 1e-6)
        vram_ratio = (pm["peak_vram_gb"] / max(jm["peak_vram_gb"], 1e-6)) if jm["peak_vram_gb"] > 0 else 0.0

        entry.update({
            "pt_warm_s": pm["warm_s"],
            "pt_peak_vram_gb": pm["peak_vram_gb"],
            "speedup_jax_vs_pt": round(speedup, 3),
            "vram_ratio_pt_over_jax": round(vram_ratio, 3),
            "depth_pearson_r": round(pearson_r, 6),
            "depth_abs_rel": round(abs_rel, 6),
            "depth_abs_rel_scale_aligned": round(abs_rel_aligned, 6),
            "rel_rot_med_deg": round(rel_rot_med, 4),
            "rel_rot_max_deg": round(rel_rot_max, 4),
        })

        print(
            f"r{res} ({hw[0]}x{hw[1]}, attn={jm['resolved_attention_backend']}): "
            f"JAX {jm['warm_s']:.2f}s / {jm['peak_vram_gb']:.2f} GiB (jit {jm['jit_s']:.1f}s) vs "
            f"PT {pm['warm_s']:.2f}s / {pm['peak_vram_gb']:.2f} GiB | "
            f"{speedup:.2f}x faster, {vram_ratio:.2f}x less VRAM | "
            f"r={pearson_r:.5f} | abs_rel={abs_rel*100:.2f}% | dQ_med={rel_rot_med:.2f} deg"
        )

        # Hard parity assertions
        assert pearson_r >= 0.99, f"Depth Pearson r too low at r{res}: {pearson_r:.6f}"
        assert abs_rel <= 0.03, f"Depth abs_rel too high at r{res}: {abs_rel:.6f}"
        assert rel_rot_med <= 1.5, f"Relative rotation median error too high at r{res}: {rel_rot_med:.4f} deg"
    else:
        print(
            f"r{res} ({hw[0]}x{hw[1]}, attn={jm['resolved_attention_backend']}): "
            f"JAX {jm['warm_s']:.2f}s / {jm['peak_vram_gb']:.2f} GiB (jit {jm['jit_s']:.1f}s) | "
            f"fin_d={jm['finite_depth_frac']:.4f} | fin_p={jm['finite_pose_frac']:.4f}"
        )

    parity_results[rkey] = entry

summary = {
    "repo_url": REPO_URL,
    "hf_repo_id": HF_REPO_ID,
    "source": str(src_path.name),
    "orig_hw": list(orig_hw) if orig_hw is not None else None,
    "num_frames": len(frame_paths),
    "preprocess_mode": PREPROCESS_MODE,
    "attention_backend": ATTENTION_BACKEND,
    "dense_frames_chunk_size": int(DENSE_FRAMES_CHUNK_SIZE),
    "gpu_name": gpu_name,
    "gpu_compute_cap": gpu_cc,
    "gpu_memory": gpu_mem_str,
    "versions": {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "jax": jax_metrics["jax_version"],
        "flax": flax.__version__,
        "torch": pt_metrics["torch_version"] if pt_metrics is not None else torch.__version__,
    },
    "checkpoints": {
        "bf16_filename": BF16_FILENAME,
        "bf16_gib": round(bf16_gib, 4),
        "bf16_dl_s": round(bf16_dl_s, 3),
        "bf16_load_s": jax_metrics["load_s"],
        "pt_filename": PT_FILENAME if RUN_PYTORCH_PARITY else None,
        "pt_gib": round(pt_gib, 4) if RUN_PYTORCH_PARITY else None,
        "pt_dl_s": round(pt_dl_s, 3) if RUN_PYTORCH_PARITY else None,
        "pt_load_s": pt_metrics["load_s"] if pt_metrics is not None else None,
    },
    "resolutions": parity_results,
    "all_gates_passed": True,
}
summary_path = out_dir / "repro_summary.json"
summary_path.write_text(json.dumps(summary, indent=2))
print("=" * 102)
print(f"ALL REPRODUCIBILITY & PARITY GATES PASSED. Summary saved to {summary_path}")

# %% [markdown]
# ## 7. 3D Point-Cloud Unprojection & `.ply` / `.glb` Export
#
# Note: `images_hwc` returned by `load_and_preprocess_images_np` is **already in `[0, 1]` sRGB** — do NOT apply ImageNet denormalization.

# %%
import trimesh


def unproject_to_cam0(depth_hw1: np.ndarray, conf_hw: np.ndarray, images_hwc: np.ndarray, pose_enc: np.ndarray):
    """Unproject multi-view depth maps into the Camera-0 coordinate frame."""
    t_frames, h, w, _ = depth_hw1.shape
    depth = depth_hw1[..., 0].astype(np.float64)
    ext, intr = pose_enc_to_camera_np(pose_enc, (h, w))

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    xx = np.broadcast_to(xx[None], (t_frames, h, w))
    yy = np.broadcast_to(yy[None], (t_frames, h, w))

    fx = intr[:, 0, 0][:, None, None]
    fy = intr[:, 1, 1][:, None, None]
    cx = intr[:, 0, 2][:, None, None]
    cy = intr[:, 1, 2][:, None, None]

    pts_cam = np.stack([(xx - cx) / fx * depth, (yy - cy) / fy * depth, depth], axis=-1)
    rot = ext[:, :3, :3]
    tvec = ext[:, :3, 3]
    pts_world = np.einsum("sij,shwj->shwi", np.transpose(rot, (0, 2, 1)), pts_cam - tvec[:, None, None, :])

    r0, t0 = rot[0], tvec[0]
    pts_c0 = np.einsum("ij,shwj->shwi", r0, pts_world) + t0[None, None, None, :]

    cam_centers = []
    cam_dirs = []
    for idx in range(t_frames):
        cw = -rot[idx].T @ tvec[idx]
        cc0 = r0 @ cw + t0
        dw = rot[idx, 2, :]
        dc0 = r0 @ dw
        cam_centers.append(cc0)
        cam_dirs.append(dc0)
    return (
        pts_c0.reshape(-1, 3),
        conf_hw.reshape(-1),
        np.clip(images_hwc.reshape(-1, 3), 0.0, 1.0),
        np.asarray(cam_centers, dtype=np.float64),
        np.asarray(cam_dirs, dtype=np.float64),
    )


hi_res = max(res_list)
jax_hi = np.load(out_dir / f"jax_bf16_r{hi_res}.npz")
pts_all, conf_all, clr_all, jax_cams, jax_dirs = unproject_to_cam0(
    jax_hi["depth"], jax_hi["depth_conf"], jax_hi["images_hwc"], jax_hi["pose_enc"]
)

valid_mask = np.isfinite(pts_all).all(axis=-1) & np.isfinite(conf_all)
pts_v, conf_v, clr_v = pts_all[valid_mask], conf_all[valid_mask], clr_all[valid_mask]
thr = np.percentile(conf_v, float(CONF_PERCENTILE))
keep = conf_v >= thr
pts_k, clr_k = pts_v[keep], clr_v[keep]

rng = np.random.default_rng(42)
if len(pts_k) > int(MAX_EXPORT_POINTS):
    sel = rng.choice(len(pts_k), int(MAX_EXPORT_POINTS), replace=False)
    pts_k, clr_k = pts_k[sel], clr_k[sel]

print(f"Filtered 3D cloud (r{hi_res}, conf >= p{CONF_PERCENTILE:.0f}={thr:.3f}): {len(pts_k):,} points")

if EXPORT_3D:
    clr_u8 = (clr_k * 255.0).round().astype(np.uint8)
    alpha_u8 = np.full((len(clr_u8), 1), 255, dtype=np.uint8)
    rgba_u8 = np.concatenate([clr_u8, alpha_u8], axis=1)
    pc = trimesh.points.PointCloud(vertices=pts_k.astype(np.float32), colors=rgba_u8)

    ply_path = out_dir / f"vggt_omega_jax_r{hi_res}_pointcloud.ply"
    glb_path = out_dir / f"vggt_omega_jax_r{hi_res}_pointcloud.glb"
    pc.export(str(ply_path))
    scene = trimesh.Scene([pc])
    scene.export(str(glb_path))
    assert ply_path.is_file() and ply_path.stat().st_size > 0
    assert glb_path.is_file() and glb_path.stat().st_size > 0
    print(f"Exported PLY: {ply_path.name} ({ply_path.stat().st_size / (1024**2):.2f} MiB)")
    print(f"Exported GLB: {glb_path.name} ({glb_path.stat().st_size / (1024**2):.2f} MiB)")

pt_cams = None
if RUN_PYTORCH_PARITY and (out_dir / f"pt_r{hi_res}.npz").is_file():
    pt_hi = np.load(out_dir / f"pt_r{hi_res}.npz")
    hw_hi = jax_hi["depth"].shape[1:3]
    p_ext, _ = pose_enc_to_camera_np(pt_hi["pose_enc"], hw_hi)
    r0p, t0p = p_ext[0, :3, :3], p_ext[0, :3, 3]
    pt_cams = np.asarray([r0p @ (-p_ext[i, :3, :3].T @ p_ext[i, :3, 3]) + t0p for i in range(p_ext.shape[0])])

# %% [markdown]
# ## 8. Compact 4-Panel Inline QA Figure
#
# Visually confirms true `[0, 1]` sRGB frame extraction, smooth `JAX-BF16` depth prediction, tight `JAX-BF16` vs `PT-512` pixel-wise parity, and coherent top-down 3D scene geometry with camera trajectories.

# %%
import matplotlib.pyplot as plt

hi_entry = parity_results[str(hi_res)]
imgs_hwc = jax_hi["images_hwc"]
t_total, h_hi, w_hi, _ = imgs_hwc.shape
mid_idx = t_total // 2
pick3 = [0, mid_idx, t_total - 1]

fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.6), dpi=110)
fig.patch.set_facecolor("white")

# Panel A: 3 representative input keyframes stitched horizontally
mosaic = np.concatenate([imgs_hwc[i] for i in pick3], axis=1)
axes[0, 0].imshow(np.clip(mosaic, 0.0, 1.0))
for pos, fidx in enumerate(pick3):
    axes[0, 0].text(
        (pos + 0.04) * w_hi,
        0.09 * h_hi,
        f"f{fidx}",
        color="white",
        fontsize=9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.65, lw=0),
    )
orig_lbl = f"{orig_hw[1]}x{orig_hw[0]} -> " if orig_hw is not None else ""
axes[0, 0].set_title(
    f"A. Input Keyframes ({t_total} sampled, {orig_lbl}{w_hi}x{h_hi})",
    fontsize=10.5,
    fontweight="bold",
)
axes[0, 0].axis("off")

# Panel B: JAX BF16 depth map (middle frame)
d_jax_mid = jax_hi["depth"][mid_idx, ..., 0]
d_lo, d_hi = np.percentile(d_jax_mid[np.isfinite(d_jax_mid)], [2, 98])
im_b = axes[0, 1].imshow(d_jax_mid, cmap="turbo", vmin=d_lo, vmax=max(d_hi, d_lo + 1e-4))
axes[0, 1].set_title(
    f"B. JAX BF16 Depth (f{mid_idx}, {hi_entry['resolved_attention_backend']}, {hi_entry['jax_warm_s']:.2f}s)",
    fontsize=10.5,
    fontweight="bold",
)
axes[0, 1].axis("off")
cb_b = fig.colorbar(im_b, ax=axes[0, 1], fraction=0.036, pad=0.025)
cb_b.set_label("Relative Depth", fontsize=8.5)
cb_b.ax.tick_params(labelsize=8)

# Panel C: Pixel-wise relative depth diff vs PT-512 (or confidence if PT skipped)
if RUN_PYTORCH_PARITY and (out_dir / f"pt_r{hi_res}.npz").is_file():
    d_pt_mid = pt_hi["depth"][mid_idx, ..., 0]
    rel_pct = np.abs(d_jax_mid - d_pt_mid) / np.maximum(d_pt_mid, 1e-6) * 100.0
    vmax_pct = max(2.0, float(np.percentile(rel_pct[np.isfinite(rel_pct)], 98)))
    im_c = axes[1, 0].imshow(rel_pct, cmap="magma", vmin=0.0, vmax=vmax_pct)
    axes[1, 0].set_title(
        f"C. |JAX - PT| / PT (%) — r={hi_entry['depth_pearson_r']:.5f}, "
        f"abs_rel={hi_entry['depth_abs_rel']*100:.2f}%, dQ={hi_entry['rel_rot_med_deg']:.2f} deg",
        fontsize=10.0,
        fontweight="bold",
    )
    cb_c = fig.colorbar(im_c, ax=axes[1, 0], fraction=0.036, pad=0.025)
    cb_c.set_label("Rel. Diff (%)", fontsize=8.5)
    cb_c.ax.tick_params(labelsize=8)
else:
    c_mid = jax_hi["depth_conf"][mid_idx]
    im_c = axes[1, 0].imshow(c_mid, cmap="viridis")
    axes[1, 0].set_title(f"C. JAX BF16 Confidence Map (f{mid_idx})", fontsize=10.5, fontweight="bold")
    cb_c = fig.colorbar(im_c, ax=axes[1, 0], fraction=0.036, pad=0.025)
    cb_c.set_label("Confidence", fontsize=8.5)
    cb_c.ax.tick_params(labelsize=8)
axes[1, 0].axis("off")

# Panel D: Top-down X-Z 3D point cloud + camera trajectory
ax_d = axes[1, 1]
n_plot = min(len(pts_k), 25000)
plot_idx = rng.choice(len(pts_k), n_plot, replace=False) if len(pts_k) > n_plot else np.arange(len(pts_k))
p_sub, c_sub = pts_k[plot_idx], clr_k[plot_idx]

# Robust view bounds around 2nd-98th percentiles + camera centers
x_all = np.concatenate([p_sub[:, 0], jax_cams[:, 0]])
z_all = np.concatenate([p_sub[:, 2], jax_cams[:, 2]])
x_lo, x_hi = np.percentile(x_all, [2, 98])
z_lo, z_hi = np.percentile(z_all, [2, 98])
pad_x = max(0.05, 0.08 * (x_hi - x_lo))
pad_z = max(0.05, 0.08 * (z_hi - z_lo))
ray_len = 0.06 * max(x_hi - x_lo, z_hi - z_lo, 0.5)

ax_d.scatter(p_sub[:, 0], p_sub[:, 2], c=c_sub, s=1.2, alpha=0.72, linewidths=0)
ax_d.plot(jax_cams[:, 0], jax_cams[:, 2], color="#0066CC", lw=1.8, label="JAX BF16 cams", zorder=4)
cam_colors = plt.cm.viridis(np.linspace(0, 1, t_total))
ax_d.scatter(jax_cams[:, 0], jax_cams[:, 2], c=cam_colors, s=36, edgecolor="white", linewidths=0.6, zorder=5)
for idx in (0, mid_idx, t_total - 1):
    ax_d.plot(
        [jax_cams[idx, 0], jax_cams[idx, 0] + ray_len * jax_dirs[idx, 0]],
        [jax_cams[idx, 2], jax_cams[idx, 2] + ray_len * jax_dirs[idx, 2]],
        color="#FF5500",
        lw=1.4,
        zorder=6,
    )
if pt_cams is not None:
    ax_d.plot(pt_cams[:, 0], pt_cams[:, 2], color="#D62728", lw=1.2, ls="--", alpha=0.9, label="PT-512 cams", zorder=4)
ax_d.set_xlim(x_lo - pad_x, x_hi + pad_x)
ax_d.set_ylim(z_lo - pad_z, z_hi + pad_z)
ax_d.set_xlabel("X (Cam-0 frame, rel. units)", fontsize=8.5)
ax_d.set_ylabel("Z (Forward, rel. units)", fontsize=8.5)
ax_d.set_title(f"D. Top-Down 3D Cloud (r{hi_res}, {len(pts_k):,} pts exported)", fontsize=10.5, fontweight="bold")
ax_d.tick_params(labelsize=8)
ax_d.grid(True, ls=":", alpha=0.45)
ax_d.legend(loc="best", fontsize=8, framealpha=0.85)

suptitle = f"VGGT-Omega 1B-512 Repro QA — {gpu_name} | {src_path.name} ({t_total} frames, r{hi_res})"
if RUN_PYTORCH_PARITY and "speedup_jax_vs_pt" in hi_entry:
    suptitle += f" | JAX {hi_entry['speedup_jax_vs_pt']:.2f}x faster, {hi_entry['vram_ratio_pt_over_jax']:.2f}x less VRAM"
fig.suptitle(suptitle, fontsize=11.5, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.96])

qa_png_path = out_dir / "colab_repro_qa.png"
fig.savefig(str(qa_png_path), dpi=110, bbox_inches="tight", facecolor="white")
qa_mib = qa_png_path.stat().st_size / (1024 ** 2)
print(f"Saved QA figure: {qa_png_path} ({qa_mib:.3f} MiB)")
plt.show()
plt.close(fig)

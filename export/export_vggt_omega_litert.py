#!/usr/bin/env python3
"""
Phased PyTorch -> <=4D NHWC TensorFlow -> LiteRT (.tflite) exporter for
VGGT-Omega 1B-512 (default: S=4 views, 224x288 balanced 4:3 r256).

Exports 8 WebGPU-native phased .tflite shards (each <= 225 MB, below the
~250 MB @litertjs/core@2.6.0 Emscripten WASM32 ceiling):
  1. vggt_enc_p1_int8.tflite        : [1, H, W, 3] -> [1, 5+N_p, 1024]  (PatchEmbed + DINOv3 0..11)
  2. vggt_enc_p2_int8.tflite        : [1, 5+N_p, 1024] -> [1, N_p, 1024] (DINOv3 12..23 + norm + slice)
  3. vggt_agg_s0_l00_04_int8.tflite : [S, N_p, 1024] -> tok [S, N_t, 1024], tap04 [S, N_p, 2048]
  4. vggt_agg_s1_l05_11_int8.tflite : [S, N_t, 1024] -> tok [S, N_t, 1024], tap11 [S, N_p, 2048]
  5. vggt_agg_s2_l12_17_int8.tflite : [S, N_t, 1024] -> tok [S, N_t, 1024], tap17 [S, N_p, 2048]
  6. vggt_agg_s3_l18_23_int8.tflite : [S, N_t, 1024] -> cam_reg23 [1, S*17, 2048], tap23 [S, N_p, 2048]
  7. vggt_camera_head_int8.tflite   : [1, S*17, 2048] -> pose_enc [S, 9]
     (or 2 halves when --split-camera-head is set)
  8. vggt_dense_head_{int8,fp16}.tflite : tap04, tap11, tap17, tap23 [1, N_p, 2048] -> depth_and_conf [1, H, W, 2]

Subprocess phases (--phase all | extract_pt | export_tf | eval_e2e):
  - Gate 1: TF Eager vs PyTorch FP32 (cos_sim >= 0.9999 per shard and E2E)
  - Gate 2: TFLite op & size audit (0 custom/Flex/XLA/L2_NORMALIZATION/TRANSPOSE_CONV/READ_VARIABLE/VAR_HANDLE;
            rank <= 4; every browser shard <= 225 MB)
  - Gate 3: Closed-loop native CPU LiteRT evaluation (all_int8 vs int8_dense_fp16) against PyTorch FP32
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PATCH_SIZE = 16
DIM = 1024
HEADS = 16
HEAD_DIM = 64
CAM_DIM = 2048
CAM_HEADS = 16
CAM_HEAD_DIM = 128
DINO_PREFIX = 5   # 1 cls + 4 storage
AGG_PREFIX = 17   # 1 camera + 16 register
REGISTER_ATTN_LAYERS = {2, 6, 9, 14, 20}
CACHED_LAYERS = (4, 11, 17, 23)
MAX_SHARD_MB = 225.0


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def quat_to_mat_xyzw_np(q: np.ndarray) -> np.ndarray:
    i, j, k, r = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    two_s = 2.0 / np.maximum((q * q).sum(axis=-1), 1e-12)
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
    return o.reshape(q.shape[:-1] + (3, 3))


def pose_enc_to_camera_np(pose_enc: np.ndarray, image_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    t_vec = pose_enc[..., :3]
    rot = quat_to_mat_xyzw_np(pose_enc[..., 3:7])
    fov_h = np.clip(pose_enc[..., 7], 1e-3, np.pi - 1e-3)
    fov_w = np.clip(pose_enc[..., 8], 1e-3, np.pi - 1e-3)
    ext = np.concatenate([rot, t_vec[..., None]], axis=-1)
    h, w = image_hw
    intr = np.zeros(pose_enc.shape[:-1] + (3, 3), dtype=np.float64)
    intr[..., 0, 0] = (w / 2.0) / np.tan(fov_w / 2.0)
    intr[..., 1, 1] = (h / 2.0) / np.tan(fov_h / 2.0)
    intr[..., 0, 2] = w / 2.0
    intr[..., 1, 2] = h / 2.0
    intr[..., 2, 2] = 1.0
    return ext, intr


def unproject_cam0_np(depth: np.ndarray, pose_enc: np.ndarray) -> np.ndarray:
    s_n, h, w = depth.shape
    ext, intr = pose_enc_to_camera_np(pose_enc, (h, w))
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    xx = np.broadcast_to(xx[None], (s_n, h, w))
    yy = np.broadcast_to(yy[None], (s_n, h, w))
    pts_cam = np.stack(
        [
            (xx - intr[:, 0, 2][:, None, None]) / intr[:, 0, 0][:, None, None] * depth,
            (yy - intr[:, 1, 2][:, None, None]) / intr[:, 1, 1][:, None, None] * depth,
            depth,
        ],
        axis=-1,
    )
    rot, tvec = ext[:, :3, :3], ext[:, :3, 3]
    pts_w = np.einsum("sij,shwj->shwi", np.transpose(rot, (0, 2, 1)), pts_cam - tvec[:, None, None, :])
    return (np.einsum("ij,shwj->shwi", rot[0], pts_w) + tvec[0][None, None, None, :]).astype(np.float32)


def rel_rot_geodesic_deg(ext_a: np.ndarray, ext_b: np.ndarray) -> np.ndarray:
    r0a, r0b = ext_a[0, :3, :3].astype(np.float64), ext_b[0, :3, :3].astype(np.float64)
    errs = []
    for idx in range(1, ext_a.shape[0]):
        rel_a = ext_a[idx, :3, :3].astype(np.float64) @ r0a.T
        rel_b = ext_b[idx, :3, :3].astype(np.float64) @ r0b.T
        cos_t = np.clip((np.trace(rel_a @ rel_b.T) - 1.0) / 2.0, -1.0, 1.0)
        errs.append(np.degrees(np.arccos(cos_t)))
    return np.asarray(errs, dtype=np.float64)


def _pack_attn_block(blk, prefix: str, dst: dict[str, np.ndarray], dim: int, has_qk_norm: bool) -> dict[str, Any]:
    dst[prefix + "n1_w"] = blk.norm1.weight.detach().cpu().numpy().astype(np.float32)
    dst[prefix + "n1_b"] = blk.norm1.bias.detach().cpu().numpy().astype(np.float32)
    qkv = blk.attn.qkv
    qkv_w = qkv.weight.detach().cpu().numpy().T.astype(np.float32)
    if qkv.bias is not None:
        if hasattr(qkv, "bias_mask") and qkv.bias_mask is not None:
            eff_b = (qkv.bias * qkv.bias_mask.to(qkv.bias.dtype)).detach().cpu().numpy().astype(np.float32)
        else:
            eff_b = qkv.bias.detach().cpu().numpy().astype(np.float32)
    else:
        eff_b = np.zeros(3 * dim, dtype=np.float32)
    dst[prefix + "q_w"] = qkv_w[:, :dim].copy()
    dst[prefix + "k_w"] = qkv_w[:, dim : 2 * dim].copy()
    dst[prefix + "v_w"] = qkv_w[:, 2 * dim :].copy()
    dst[prefix + "q_b"] = eff_b[:dim].copy()
    dst[prefix + "k_b"] = eff_b[dim : 2 * dim].copy()
    dst[prefix + "v_b"] = eff_b[2 * dim :].copy()
    meta: dict[str, Any] = {
        "n1_eps": float(blk.norm1.eps),
        "n2_eps": float(blk.norm2.eps),
        "has_qk_norm": bool(has_qk_norm),
        "has_ls": hasattr(blk, "ls1") and hasattr(blk.ls1, "gamma"),
    }
    if has_qk_norm:
        dst[prefix + "qn_w"] = blk.attn.q_norm.weight.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "qn_b"] = blk.attn.q_norm.bias.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "kn_w"] = blk.attn.k_norm.weight.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "kn_b"] = blk.attn.k_norm.bias.detach().cpu().numpy().astype(np.float32)
        meta["qn_eps"] = float(blk.attn.q_norm.eps)
        meta["kn_eps"] = float(blk.attn.k_norm.eps)
    dst[prefix + "proj_w"] = blk.attn.proj.weight.detach().cpu().numpy().T.astype(np.float32)
    dst[prefix + "proj_b"] = blk.attn.proj.bias.detach().cpu().numpy().astype(np.float32)
    if meta["has_ls"]:
        dst[prefix + "ls1"] = blk.ls1.gamma.detach().cpu().numpy().astype(np.float32)
        dst[prefix + "ls2"] = blk.ls2.gamma.detach().cpu().numpy().astype(np.float32)
    dst[prefix + "n2_w"] = blk.norm2.weight.detach().cpu().numpy().astype(np.float32)
    dst[prefix + "n2_b"] = blk.norm2.bias.detach().cpu().numpy().astype(np.float32)
    dst[prefix + "fc1_w"] = blk.mlp.fc1.weight.detach().cpu().numpy().T.astype(np.float32)
    dst[prefix + "fc1_b"] = blk.mlp.fc1.bias.detach().cpu().numpy().astype(np.float32)
    dst[prefix + "fc2_w"] = blk.mlp.fc2.weight.detach().cpu().numpy().T.astype(np.float32)
    dst[prefix + "fc2_b"] = blk.mlp.fc2.bias.detach().cpu().numpy().astype(np.float32)
    return meta


def _pad_rope(sin: np.ndarray, cos: np.ndarray, prefix_len: int) -> tuple[np.ndarray, np.ndarray]:
    d = sin.shape[-1]
    pad_s = np.zeros((prefix_len, d), dtype=np.float32)
    pad_c = np.ones((prefix_len, d), dtype=np.float32)
    sin_p = np.concatenate([pad_s, sin.astype(np.float32)], axis=0)[None, None, :, :]
    cos_p = np.concatenate([pad_c, cos.astype(np.float32)], axis=0)[None, None, :, :]
    return sin_p, cos_p


def extract_pt_phase(ckpt_path: Path, sample_dir: Path, bridge_dir: Path, height: int, width: int, num_views: int) -> None:
    import torch
    from vggt_omega.models import VGGTOmega as PTModel
    from vggt_omega.models.heads.utils import create_uv_grid, position_grid_to_embed
    from vggt_omega.utils.load_fn import load_and_preprocess_images_np

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    assert height % PATCH_SIZE == 0 and width % PATCH_SIZE == 0
    patch_h, patch_w = height // PATCH_SIZE, width // PATCH_SIZE
    n_patches = patch_h * patch_w
    n_dino = DINO_PREFIX + n_patches
    n_tok = AGG_PREFIX + n_patches

    frame_paths = sorted(str(p) for p in sample_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    assert len(frame_paths) >= num_views, f"Need {num_views} frames in {sample_dir}, found {len(frame_paths)}"
    frame_paths = frame_paths[:num_views]

    x_np = load_and_preprocess_images_np(frame_paths, mode="balanced", image_resolution=256, patch_size=PATCH_SIZE)
    assert tuple(x_np.shape[2:]) == (height, width), (
        f"Preprocessed frame shape {x_np.shape[2:]} != expected ({height}, {width}); pass matching --height/--width"
    )
    imgs_nhwc = np.transpose(x_np, (0, 2, 3, 1)).astype(np.float32)

    print(f"[VGGT-PT] Loading {ckpt_path} ...", flush=True)
    t0 = time.time()
    model = PTModel(patch_size=PATCH_SIZE, embed_dim=DIM, enable_camera=True, enable_depth=True, enable_alignment=False)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state, strict=True)
    del state
    model = model.float().eval()

    x_pt = torch.from_numpy(x_np).unsqueeze(0).float()

    # Exact FP32 reference capture across every shard boundary
    with torch.no_grad():
        agg = model.aggregator
        pe = agg.patch_embed
        img_norm = (x_pt - agg._resnet_mean) / agg._resnet_std
        img_flat = img_norm.view(num_views, 3, height, width)

        dino_tok, (ph_chk, pw_chk) = pe.prepare_tokens_with_masks(img_flat)
        assert (ph_chk, pw_chk) == (patch_h, patch_w)
        d_sin, d_cos = pe.rope_embed(H=patch_h, W=patch_w)
        d_rope = (d_sin.float(), d_cos.float())

        dino_p1_out = None
        for bi, blk in enumerate(pe.blocks):
            dino_tok = blk(dino_tok, d_rope)
            if bi == 11:
                dino_p1_out = dino_tok.clone()
        dino_norm = pe.norm(dino_tok)
        patch_tokens_ref = dino_norm[:, DINO_PREFIX:, :].clone()

        # Aggregator shards
        from vggt_omega.models.aggregator import slice_expand_and_flatten
        cam_tok_exp = slice_expand_and_flatten(agg.camera_token, 1, num_views)
        reg_tok_exp = slice_expand_and_flatten(agg.register_token, 1, num_views)
        tokens = torch.cat([cam_tok_exp, reg_tok_exp, patch_tokens_ref], dim=1)
        a_sin, a_cos = agg.rope_embed(H=patch_h, W=patch_w)
        a_rope = (a_sin.float(), a_cos.float())

        agg_s0_tok = agg_s1_tok = agg_s2_tok = None
        taps: dict[int, torch.Tensor] = {}
        cam_reg23_ref = None
        outputs_list: list[torch.Tensor | None] = []
        for bi in range(agg.depth):
            tokens, frame_tokens = agg._run_frame_block(tokens, 1, num_views, n_tok, DIM, bi, a_rope)
            tokens = agg._run_inter_frame_attention_block(tokens, 1, num_views, n_tok, DIM, bi, agg.inter_frame_attention_types[bi])
            if bi in agg.cached_layer_indices:
                cat_out = torch.cat([frame_tokens, tokens], dim=-1)
                outputs_list.append(cat_out)
                taps[bi] = cat_out[0, :, AGG_PREFIX:, :].clone()
                if bi == 23:
                    cam_reg23_ref = cat_out[0, :, :AGG_PREFIX, :].reshape(1, num_views * AGG_PREFIX, CAM_DIM).clone()
            else:
                outputs_list.append(None)
            if bi == 4:
                agg_s0_tok = tokens[0].clone()
            elif bi == 11:
                agg_s1_tok = tokens[0].clone()
            elif bi == 17:
                agg_s2_tok = tokens[0].clone()

        # Verify against full model.forward() in FP32
        pose_ref = model.camera_head(outputs_list, patch_token_start=AGG_PREFIX)[0].clone()
        depth_ref, conf_ref = model.dense_head(outputs_list, images=x_pt, patch_token_start=AGG_PREFIX, frames_chunk_size=1)
        depth_ref = depth_ref[0, ..., 0].clone()
        conf_ref = conf_ref[0].clone()

        # Also check full model(x_pt) match (CPU disables cuda autocast)
        full_preds = model(x_pt)
        assert float(torch.max(torch.abs(full_preds["pose_enc"][0] - pose_ref))) < 1e-5
        assert float(torch.max(torch.abs(full_preds["depth"][0, ..., 0] - depth_ref))) < 1e-5

        # CameraHead midpoint ref (for optional --split-camera-head)
        ch = model.camera_head
        c_tok = ch.token_norm(cam_reg23_ref)
        cam_mid_ref = None
        for ci, blk in enumerate(ch.trunk):
            c_tok = blk(c_tok, None)
            if ci == 1:
                cam_mid_ref = c_tok.clone()

    bridge_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "height": height,
        "width": width,
        "patch_h": patch_h,
        "patch_w": patch_w,
        "n_patches": n_patches,
        "n_dino": n_dino,
        "n_tok": n_tok,
        "num_views": num_views,
        "register_attn_layers": sorted(REGISTER_ATTN_LAYERS),
        "cached_layers": list(CACHED_LAYERS),
        "dino_final_norm_eps": float(pe.norm.eps),
        "cam_token_norm_eps": float(ch.token_norm.eps),
        "cam_trunk_norm_eps": float(ch.trunk_norm.eps),
        "dense_norm_eps": float(model.dense_head.norm.eps),
        "final_shuffle_factor": int(model.dense_head.final_shuffle_factor),
    }

    # --- Pack enc_p1 & enc_p2 ---
    d_sin_p, d_cos_p = _pad_rope(d_sin.numpy(), d_cos.numpy(), DINO_PREFIX)
    enc1_w: dict[str, np.ndarray] = {
        "resnet_mean": np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3),
        "resnet_inv_std": (1.0 / np.array([0.229, 0.224, 0.225], dtype=np.float32)).reshape(1, 1, 1, 3),
        "patch_proj_w": np.transpose(pe.patch_embed.proj.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32),
        "patch_proj_b": pe.patch_embed.proj.bias.detach().cpu().numpy().astype(np.float32),
        "cls_token": pe.cls_token.detach().cpu().numpy().astype(np.float32),
        "storage_tokens": pe.storage_tokens.detach().cpu().numpy().astype(np.float32),
        "rope_sin": d_sin_p,
        "rope_cos": d_cos_p,
    }
    meta["enc_p1_blocks"] = [_pack_attn_block(pe.blocks[bi], f"b{bi}_", enc1_w, DIM, False) for bi in range(0, 12)]
    np.savez(bridge_dir / "enc_p1_weights.npz", **enc1_w)

    enc2_w: dict[str, np.ndarray] = {
        "rope_sin": d_sin_p,
        "rope_cos": d_cos_p,
        "final_norm_w": pe.norm.weight.detach().cpu().numpy().astype(np.float32),
        "final_norm_b": pe.norm.bias.detach().cpu().numpy().astype(np.float32),
    }
    meta["enc_p2_blocks"] = [_pack_attn_block(pe.blocks[bi], f"b{bi}_", enc2_w, DIM, False) for bi in range(12, 24)]
    np.savez(bridge_dir / "enc_p2_weights.npz", **enc2_w)

    # --- Pack agg shards ---
    a_sin_p, a_cos_p = _pad_rope(a_sin.numpy(), a_cos.numpy(), AGG_PREFIX)
    agg_ranges = [
        ("s0", 0, 4),
        ("s1", 5, 11),
        ("s2", 12, 17),
        ("s3", 18, 23),
    ]
    for sname, lo, hi in agg_ranges:
        sw: dict[str, np.ndarray] = {"rope_sin": a_sin_p, "rope_cos": a_cos_p}
        if sname == "s0":
            c0 = agg.camera_token[0, 0:1].detach().cpu().numpy().astype(np.float32)
            c1 = np.repeat(agg.camera_token[0, 1:2].detach().cpu().numpy().astype(np.float32), num_views - 1, axis=0)
            r0 = agg.register_token[0, 0:1].detach().cpu().numpy().astype(np.float32)
            r1 = np.repeat(agg.register_token[0, 1:2].detach().cpu().numpy().astype(np.float32), num_views - 1, axis=0)
            sw["cam_tok_all"] = np.concatenate([c0, c1], axis=0)
            sw["reg_tok_all"] = np.concatenate([r0, r1], axis=0)
        bmetas = []
        for bi in range(lo, hi + 1):
            fm = _pack_attn_block(agg.frame_blocks[bi], f"f{bi}_", sw, DIM, True)
            im = _pack_attn_block(agg.inter_frame_blocks[bi], f"i{bi}_", sw, DIM, True)
            bmetas.append({"idx": bi, "frame": fm, "inter": im, "inter_type": agg.inter_frame_attention_types[bi]})
        meta[f"agg_{sname}_blocks"] = bmetas
        np.savez(bridge_dir / f"agg_{sname}_weights.npz", **sw)

    # --- Pack camera_head ---
    cam_w: dict[str, np.ndarray] = {
        "token_norm_w": ch.token_norm.weight.detach().cpu().numpy().astype(np.float32),
        "token_norm_b": ch.token_norm.bias.detach().cpu().numpy().astype(np.float32),
        "trunk_norm_w": ch.trunk_norm.weight.detach().cpu().numpy().astype(np.float32),
        "trunk_norm_b": ch.trunk_norm.bias.detach().cpu().numpy().astype(np.float32),
        "cb0_w": ch.camera_branch[0].weight.detach().cpu().numpy().T.astype(np.float32),
        "cb0_b": ch.camera_branch[0].bias.detach().cpu().numpy().astype(np.float32),
        "cb2_w": ch.camera_branch[2].weight.detach().cpu().numpy().T.astype(np.float32),
        "cb2_b": ch.camera_branch[2].bias.detach().cpu().numpy().astype(np.float32),
    }
    meta["cam_blocks"] = [_pack_attn_block(ch.trunk[bi], f"c{bi}_", cam_w, CAM_DIM, False) for bi in range(len(ch.trunk))]
    np.savez(bridge_dir / "cam_weights.npz", **cam_w)

    # --- Pack dense_head ---
    dh = model.dense_head
    ar = float(width) / float(height)
    den_w: dict[str, np.ndarray] = {
        "norm_w": dh.norm.weight.detach().cpu().numpy().astype(np.float32),
        "norm_b": dh.norm.bias.detach().cpu().numpy().astype(np.float32),
    }

    def precompute_uv(ph_i: int, pw_i: int, c_i: int) -> np.ndarray:
        with torch.no_grad():
            uv = create_uv_grid(pw_i, ph_i, aspect_ratio=ar, dtype=torch.float32, device=torch.device("cpu"))
            emb = position_grid_to_embed(uv, c_i) * 0.1
            return emb.unsqueeze(0).numpy().astype(np.float32)  # [1, ph_i, pw_i, c_i]

    proj_out_ch = []
    for fi in range(4):
        p = dh.projects[fi]
        oc = int(p.out_channels)
        proj_out_ch.append(oc)
        den_w[f"proj{fi}_w"] = np.transpose(p.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
        den_w[f"proj{fi}_b"] = p.bias.detach().cpu().numpy().astype(np.float32)
        den_w[f"uv_proj{fi}"] = precompute_uv(patch_h, patch_w, oc)

        rl = dh.resize_layers[fi]
        if fi == 0:  # ConvTranspose2d(256, 256, 4, 4)
            w_ct = rl.weight.detach().cpu().numpy().astype(np.float32)
            den_w["rz0_w"] = np.transpose(w_ct, (0, 2, 3, 1)).reshape(1, 1, oc, 16 * oc)
            den_w["rz0_b"] = rl.bias.detach().cpu().numpy().astype(np.float32)
        elif fi == 1:  # ConvTranspose2d(512, 512, 2, 2)
            w_ct = rl.weight.detach().cpu().numpy().astype(np.float32)
            den_w["rz1_w"] = np.transpose(w_ct, (0, 2, 3, 1)).reshape(1, 1, oc, 4 * oc)
            den_w["rz1_b"] = rl.bias.detach().cpu().numpy().astype(np.float32)
        elif fi == 3:  # Conv2d(1024, 1024, 3, stride=2, padding=1 zeros)
            den_w["rz3_w"] = np.transpose(rl.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
            den_w["rz3_b"] = rl.bias.detach().cpu().numpy().astype(np.float32)

    for fi in range(1, 5):
        rn = getattr(dh.scratch, f"layer{fi}_rn")
        den_w[f"l{fi}_rn_w"] = np.transpose(rn.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)

    def pack_rcu(rcu, pfx: str) -> None:
        den_w[pfx + "c1_w"] = np.transpose(rcu.conv1.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
        den_w[pfx + "c1_b"] = rcu.conv1.bias.detach().cpu().numpy().astype(np.float32)
        den_w[pfx + "c2_w"] = np.transpose(rcu.conv2.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
        den_w[pfx + "c2_b"] = rcu.conv2.bias.detach().cpu().numpy().astype(np.float32)

    for ri in range(1, 5):
        rf = getattr(dh.scratch, f"refinenet{ri}")
        pfx = f"rf{ri}_"
        den_w[pfx + "out_w"] = np.transpose(rf.out_conv.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
        den_w[pfx + "out_b"] = rf.out_conv.bias.detach().cpu().numpy().astype(np.float32)
        if rf.has_residual:
            pack_rcu(rf.resConfUnit1, pfx + "rcu1_")
        pack_rcu(rf.resConfUnit2, pfx + "rcu2_")

    fused_h, fused_w = patch_h * 4, patch_w * 4
    fused_c = int(dh.scratch.refinenet1.out_conv.out_channels)
    den_w["uv_fused"] = precompute_uv(fused_h, fused_w, fused_c)
    den_w["out_depth_w"] = np.transpose(dh.proj.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
    den_w["out_depth_b"] = dh.proj.bias.detach().cpu().numpy().astype(np.float32)
    den_w["out_conf_w"] = np.transpose(dh.proj_conf.weight.detach().cpu().numpy(), (2, 3, 1, 0)).astype(np.float32)
    den_w["out_conf_b"] = dh.proj_conf.bias.detach().cpu().numpy().astype(np.float32)
    meta["dense_proj_out_ch"] = proj_out_ch
    meta["dense_fused_hw"] = [fused_h, fused_w]
    np.savez(bridge_dir / "dense_weights.npz", **den_w)

    np.savez(
        bridge_dir / "pt_refs.npz",
        imgs_nhwc=imgs_nhwc,
        dino_p1_out=dino_p1_out.numpy().astype(np.float32),
        patch_tokens=patch_tokens_ref.numpy().astype(np.float32),
        agg_s0_tok=agg_s0_tok.numpy().astype(np.float32),
        agg_s1_tok=agg_s1_tok.numpy().astype(np.float32),
        agg_s2_tok=agg_s2_tok.numpy().astype(np.float32),
        tap04=taps[4].numpy().astype(np.float32),
        tap11=taps[11].numpy().astype(np.float32),
        tap17=taps[17].numpy().astype(np.float32),
        tap23=taps[23].numpy().astype(np.float32),
        cam_reg23=cam_reg23_ref.numpy().astype(np.float32),
        cam_mid=cam_mid_ref.numpy().astype(np.float32),
        pose=pose_ref.numpy().astype(np.float32),
        depth=depth_ref.numpy().astype(np.float32),
        conf=conf_ref.numpy().astype(np.float32),
    )
    (bridge_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[VGGT-PT] Extracted all shard weights & FP32 refs in {time.time() - t0:.1f}s -> {bridge_dir}", flush=True)


def _setup_cpu_tf():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import tensorflow as tf
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
    try:
        import ai_edge_litert.interpreter as litert
        litert_cls = litert.Interpreter
        rt_name = "ai_edge_litert"
    except ImportError:
        litert_cls = tf.lite.Interpreter
        rt_name = "tf.lite.Interpreter"
    return tf, litert_cls, rt_name


def _tf_ops(tf):
    def tf_layernorm(x, gamma, beta, eps: float):
        mean, var = tf.nn.moments(x, axes=[-1], keepdims=True)
        out = (x - mean) * tf.math.rsqrt(var + eps)
        if gamma is not None and beta is not None:
            out = out * gamma + beta
        return out

    def tf_apply_rope_padded(t, sin_p, cos_p):
        d = t.shape[-1]
        half = d // 2
        rot = tf.concat([-t[..., half:], t[..., :half]], axis=-1)
        return (t * cos_p) + (rot * sin_p)

    def tf_conv3_zpad(x, k, b=None, stride: int = 1):
        xp = tf.pad(x, [[0, 0], [1, 1], [1, 1], [0, 0]], mode="CONSTANT", constant_values=0.0)
        y = tf.nn.conv2d(xp, k, strides=[1, stride, stride, 1], padding="VALID")
        return (y + b) if b is not None else y

    def tf_attn_block(x, W, pfx: str, bm: dict[str, Any], b_sz: int, n_seq: int, dim: int, n_heads: int, h_dim: int, rope_sin=None, rope_cos=None, head_chunk: int | None = None):
        scale_qk = float(h_dim ** -0.5)
        h1 = tf_layernorm(x, W[pfx + "n1_w"], W[pfx + "n1_b"], bm["n1_eps"])
        q = tf.transpose(tf.reshape(tf.matmul(h1, W[pfx + "q_w"]) + W[pfx + "q_b"], [b_sz, n_seq, n_heads, h_dim]), [0, 2, 1, 3])
        k = tf.transpose(tf.reshape(tf.matmul(h1, W[pfx + "k_w"]) + W[pfx + "k_b"], [b_sz, n_seq, n_heads, h_dim]), [0, 2, 1, 3])
        v = tf.transpose(tf.reshape(tf.matmul(h1, W[pfx + "v_w"]) + W[pfx + "v_b"], [b_sz, n_seq, n_heads, h_dim]), [0, 2, 1, 3])
        if bm["has_qk_norm"]:
            q = tf_layernorm(q, W[pfx + "qn_w"], W[pfx + "qn_b"], bm["qn_eps"])
            k = tf_layernorm(k, W[pfx + "kn_w"], W[pfx + "kn_b"], bm["kn_eps"])
        if rope_sin is not None and rope_cos is not None:
            q = tf_apply_rope_padded(q, rope_sin, rope_cos)
            k = tf_apply_rope_padded(k, rope_sin, rope_cos)
        q_sc = q * scale_qk
        if head_chunk is not None and n_heads > head_chunk:
            outs = []
            for h0 in range(0, n_heads, head_chunk):
                h1_i = min(h0 + head_chunk, n_heads)
                att_c = tf.nn.softmax(tf.matmul(q_sc[:, h0:h1_i], k[:, h0:h1_i], transpose_b=True), axis=-1)
                outs.append(tf.matmul(att_c, v[:, h0:h1_i]))
            ao_4d = tf.concat(outs, axis=1)
        else:
            att = tf.nn.softmax(tf.matmul(q_sc, k, transpose_b=True), axis=-1)
            ao_4d = tf.matmul(att, v)
        aout = tf.reshape(tf.transpose(ao_4d, [0, 2, 1, 3]), [b_sz, n_seq, dim])
        aout = tf.matmul(aout, W[pfx + "proj_w"]) + W[pfx + "proj_b"]
        if bm["has_ls"]:
            aout = aout * W[pfx + "ls1"]
        x = x + aout

        h2 = tf_layernorm(x, W[pfx + "n2_w"], W[pfx + "n2_b"], bm["n2_eps"])
        mout = tf.nn.gelu(tf.matmul(h2, W[pfx + "fc1_w"]) + W[pfx + "fc1_b"], approximate=False)
        mout = tf.matmul(mout, W[pfx + "fc2_w"]) + W[pfx + "fc2_b"]
        if bm["has_ls"]:
            mout = mout * W[pfx + "ls2"]
        return x + mout

    return tf_layernorm, tf_conv3_zpad, tf_attn_block


def _convert_and_gate2(tf, litert_cls, tf_mod, concrete_fn, sm_dir: Path, models_dir: Path, stem: str, tiers=("int8",)) -> dict[str, Any]:
    shutil.rmtree(sm_dir, ignore_errors=True)
    t_sm = time.time()
    tf.saved_model.save(tf_mod, str(sm_dir), signatures={"serving_default": concrete_fn})
    sm_s = round(time.time() - t_sm, 2)
    tf.keras.backend.clear_session()
    gc.collect()

    out_tiers: dict[str, Any] = {}
    for tier in tiers:
        fname = f"{stem}_{tier}.tflite"
        out_path = models_dir / fname
        t_c = time.time()
        conv = tf.lite.TFLiteConverter.from_saved_model(str(sm_dir), signature_keys=["serving_default"])
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        if tier == "fp16":
            conv.target_spec.supported_types = [tf.float16]
        tfl_bytes = conv.convert()
        out_path.write_bytes(tfl_bytes)
        conv_s = round(time.time() - t_c, 2)
        del tfl_bytes, conv
        gc.collect()

        mb = round(out_path.stat().st_size / 1e6, 2)
        mib = round(out_path.stat().st_size / (1024 * 1024), 2)
        assert mb <= MAX_SHARD_MB, f"Shard {fname} exceeds {MAX_SHARD_MB} MB ceiling: {mb:.2f} MB"

        itp = litert_cls(model_path=str(out_path), num_threads=min(8, os.cpu_count() or 4))
        itp.allocate_tensors()
        in_dets = itp.get_input_details()
        out_dets = itp.get_output_details()
        assert all(int(v) > 0 for d in in_dets + out_dets for v in d["shape"]), f"Dynamic I/O dim in {fname}"
        assert all(d["dtype"] in (np.float32, np.int32) for d in in_dets + out_dets), f"Unsupported I/O dtype in {fname}"
        ten_dets = itp.get_tensor_details()
        max_rank = max((len(d["shape"]) for d in ten_dets), default=0)
        assert max_rank <= 4, f"Disallowed tensor rank {max_rank} > 4 in {fname}"

        ops = sorted({str(d.get("op_name", "UNKNOWN")) for d in itp._get_ops_details()}) if hasattr(itp, "_get_ops_details") else []
        bad_ops = [
            op for op in ops
            if op.startswith("Flex") or "Xla" in op or "CUSTOM" in op
            or op in {"L2_NORMALIZATION", "TRANSPOSE_CONV", "READ_VARIABLE", "VAR_HANDLE", "BROADCAST_TO"}
        ]
        assert not bad_ops, f"Disallowed ops in {fname}: {bad_ops}"

        out_tiers[tier] = {
            "file": fname,
            "mb": mb,
            "mib": mib,
            "saved_model_s": sm_s,
            "convert_s": conv_s,
            "max_tensor_rank": int(max_rank),
            "unique_ops": ops,
            "bad_ops": bad_ops,
            "inputs_io": [{"index": int(d["index"]), "name": str(d["name"]), "shape": [int(v) for v in d["shape"]]} for d in in_dets],
            "outputs_io": [{"index": int(d["index"]), "name": str(d["name"]), "shape": [int(v) for v in d["shape"]]} for d in out_dets],
        }
        print(
            f"[Gate2 VGGT] {fname:36s}: {mb:6.2f} MB ({mib:6.2f} MiB) | max_rank={max_rank} | ops={len(ops)} (0 bad)",
            flush=True,
        )
        del itp
        gc.collect()

    shutil.rmtree(sm_dir, ignore_errors=True)
    return out_tiers


def export_tf_phase(bridge_dir: Path, models_dir: Path, output_dir: Path, split_camera_head: bool) -> None:
    tf, litert_cls, rt_name = _setup_cpu_tf()
    tf_layernorm, tf_conv3_zpad, tf_attn_block = _tf_ops(tf)
    meta = json.loads((bridge_dir / "meta.json").read_text())
    refs_npz = np.load(bridge_dir / "pt_refs.npz")
    refs = {k: refs_npz[k] for k in refs_npz.files}
    refs_npz.close()

    H, W = int(meta["height"]), int(meta["width"])
    PH, PW = int(meta["patch_h"]), int(meta["patch_w"])
    NP, ND, NT = int(meta["n_patches"]), int(meta["n_dino"]), int(meta["n_tok"])
    S = int(meta["num_views"])
    models_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    eager_report: dict[str, Any] = {}
    shards_report: dict[str, Any] = {}

    def load_vars(name: str):
        z = np.load(bridge_dir / name)
        d = {k: tf.Variable(z[k], trainable=False, dtype=tf.float32, name=k) for k in z.files}
        z.close()
        return d

    # 1. vggt_enc_p1
    W_e1 = load_vars("enc_p1_weights.npz")
    class EncP1TF(tf.Module):
        def __init__(self):
            super().__init__()
            self._vars = list(W_e1.values())
        @tf.function(input_signature=[tf.TensorSpec(shape=(1, H, W, 3), dtype=tf.float32, name="image")], autograph=False)
        def __call__(self, image):
            x = (image - W_e1["resnet_mean"]) * W_e1["resnet_inv_std"]
            x = tf.nn.conv2d(x, W_e1["patch_proj_w"], strides=[1, PATCH_SIZE, PATCH_SIZE, 1], padding="VALID") + W_e1["patch_proj_b"]
            x = tf.reshape(x, [1, NP, DIM])
            x = tf.concat([W_e1["cls_token"], W_e1["storage_tokens"], x], axis=1)
            for bi, bm in enumerate(meta["enc_p1_blocks"]):
                x = tf_attn_block(x, W_e1, f"b{bi}_", bm, 1, ND, DIM, HEADS, HEAD_DIM, W_e1["rope_sin"], W_e1["rope_cos"])
            return {"hidden": x}
    m = EncP1TF()
    e_out = np.concatenate([m(tf.constant(refs["imgs_nhwc"][s:s+1]))["hidden"].numpy() for s in range(S)], axis=0)
    ec, em = cos_sim(e_out, refs["dino_p1_out"]), float(np.max(np.abs(e_out - refs["dino_p1_out"])))
    eager_report["enc_p1"] = {"cos_sim": round(ec, 7), "max_abs": round(em, 6)}
    print(f"[Gate1 VGGT Eager] enc_p1      : cos={ec:.7f} max_abs={em:.6f}", flush=True)
    assert ec >= 0.9999
    shards_report["enc_p1"] = _convert_and_gate2(tf, litert_cls, m, m.__call__.get_concrete_function(), bridge_dir / "sm_e1", models_dir, "vggt_enc_p1", ("int8",))
    del m, W_e1; gc.collect()

    # 2. vggt_enc_p2
    W_e2 = load_vars("enc_p2_weights.npz")
    class EncP2TF(tf.Module):
        def __init__(self):
            super().__init__()
            self._vars = list(W_e2.values())
        @tf.function(input_signature=[tf.TensorSpec(shape=(1, ND, DIM), dtype=tf.float32, name="hidden")], autograph=False)
        def __call__(self, hidden):
            x = hidden
            for off, bm in enumerate(meta["enc_p2_blocks"]):
                bi = 12 + off
                x = tf_attn_block(x, W_e2, f"b{bi}_", bm, 1, ND, DIM, HEADS, HEAD_DIM, W_e2["rope_sin"], W_e2["rope_cos"])
            x = tf_layernorm(x, W_e2["final_norm_w"], W_e2["final_norm_b"], meta["dino_final_norm_eps"])
            return {"patch_tokens": x[:, DINO_PREFIX:, :]}
    m = EncP2TF()
    e_out = np.concatenate([m(tf.constant(refs["dino_p1_out"][s:s+1]))["patch_tokens"].numpy() for s in range(S)], axis=0)
    ec, em = cos_sim(e_out, refs["patch_tokens"]), float(np.max(np.abs(e_out - refs["patch_tokens"])))
    eager_report["enc_p2"] = {"cos_sim": round(ec, 7), "max_abs": round(em, 6)}
    print(f"[Gate1 VGGT Eager] enc_p2      : cos={ec:.7f} max_abs={em:.6f}", flush=True)
    assert ec >= 0.9999
    shards_report["enc_p2"] = _convert_and_gate2(tf, litert_cls, m, m.__call__.get_concrete_function(), bridge_dir / "sm_e2", models_dir, "vggt_enc_p2", ("int8",))
    del m, W_e2; gc.collect()

    # 3-6. agg_s0..s3
    agg_specs = [
        ("s0", "vggt_agg_s0_l00_04", "patch_tokens", refs["patch_tokens"], "tok_out", refs["agg_s0_tok"], "tap04", refs["tap04"]),
        ("s1", "vggt_agg_s1_l05_11", "tok_in", refs["agg_s0_tok"], "tok_out", refs["agg_s1_tok"], "tap11", refs["tap11"]),
        ("s2", "vggt_agg_s2_l12_17", "tok_in", refs["agg_s1_tok"], "tok_out", refs["agg_s2_tok"], "tap17", refs["tap17"]),
        ("s3", "vggt_agg_s3_l18_23", "tok_in", refs["agg_s2_tok"], "cam_reg23", refs["cam_reg23"], "tap23", refs["tap23"]),
    ]
    for sname, stem, in_name, in_ref, out1_name, out1_ref, tap_name, tap_ref in agg_specs:
        Ws = load_vars(f"agg_{sname}_weights.npz")
        bmetas = meta[f"agg_{sname}_blocks"]
        in_seq = NP if sname == "s0" else NT
        is_last = (sname == "s3")
        is_first = (sname == "s0")

        def make_agg_mod(Ws_c, bm_c, in_s, first_f, last_f, in_nm, o1_nm, tp_nm):
            class AggShardTF(tf.Module):
                def __init__(self):
                    super().__init__()
                    self._vars = list(Ws_c.values())
                @tf.function(input_signature=[tf.TensorSpec(shape=(S, in_s, DIM), dtype=tf.float32, name=in_nm)], autograph=False)
                def __call__(self, inp):
                    x = tf.concat([Ws_c["cam_tok_all"], Ws_c["reg_tok_all"], inp], axis=1) if first_f else inp
                    frame_tok = x
                    for bm in bm_c:
                        bi = bm["idx"]
                        x = tf_attn_block(x, Ws_c, f"f{bi}_", bm["frame"], S, NT, DIM, HEADS, HEAD_DIM, Ws_c["rope_sin"], Ws_c["rope_cos"], head_chunk=None)
                        frame_tok = x
                        if bm["inter_type"] == "register":
                            cr = tf.reshape(x[:, :AGG_PREFIX, :], [1, S * AGG_PREFIX, DIM])
                            cr = tf_attn_block(cr, Ws_c, f"i{bi}_", bm["inter"], 1, S * AGG_PREFIX, DIM, HEADS, HEAD_DIM, head_chunk=None)
                            cr = tf.reshape(cr, [S, AGG_PREFIX, DIM])
                            x = tf.concat([cr, x[:, AGG_PREFIX:, :]], axis=1)
                        else:
                            xg = tf.reshape(x, [1, S * NT, DIM])
                            xg = tf_attn_block(xg, Ws_c, f"i{bi}_", bm["inter"], 1, S * NT, DIM, HEADS, HEAD_DIM, head_chunk=4)
                            x = tf.reshape(xg, [S, NT, DIM])
                    tap = tf.concat([frame_tok[:, AGG_PREFIX:, :], x[:, AGG_PREFIX:, :]], axis=-1)
                    if last_f:
                        cr23 = tf.reshape(tf.concat([frame_tok[:, :AGG_PREFIX, :], x[:, :AGG_PREFIX, :]], axis=-1), [1, S * AGG_PREFIX, CAM_DIM])
                        return {o1_nm: cr23, tp_nm: tap}
                    return {o1_nm: x, tp_nm: tap}
            return AggShardTF()

        m = make_agg_mod(Ws, bmetas, in_seq, is_first, is_last, in_name, out1_name, tap_name)
        res = m(tf.constant(in_ref))
        c1, m1 = cos_sim(res[out1_name].numpy(), out1_ref), float(np.max(np.abs(res[out1_name].numpy() - out1_ref)))
        ct, mt = cos_sim(res[tap_name].numpy(), tap_ref), float(np.max(np.abs(res[tap_name].numpy() - tap_ref)))
        eager_report[f"agg_{sname}"] = {
            f"{out1_name}_cos": round(c1, 7), f"{out1_name}_max": round(m1, 6),
            f"{tap_name}_cos": round(ct, 7), f"{tap_name}_max": round(mt, 6),
        }
        print(f"[Gate1 VGGT Eager] agg_{sname}      : {out1_name}_cos={c1:.7f} | {tap_name}_cos={ct:.7f}", flush=True)
        assert c1 >= 0.9999 and ct >= 0.9999
        shards_report[f"agg_{sname}"] = _convert_and_gate2(tf, litert_cls, m, m.__call__.get_concrete_function(), bridge_dir / f"sm_{sname}", models_dir, stem, ("int8",))
        del m, Ws; gc.collect()

    # 7. camera_head (monolithic <=225 MB or split 2 halves)
    Wc = load_vars("cam_weights.npz")
    if not split_camera_head:
        class CamHeadTF(tf.Module):
            def __init__(self):
                super().__init__()
                self._vars = list(Wc.values())
            @tf.function(input_signature=[tf.TensorSpec(shape=(1, S * AGG_PREFIX, CAM_DIM), dtype=tf.float32, name="cam_reg23")], autograph=False)
            def __call__(self, cam_reg23):
                x = tf_layernorm(cam_reg23, Wc["token_norm_w"], Wc["token_norm_b"], meta["cam_token_norm_eps"])
                for bi, bm in enumerate(meta["cam_blocks"]):
                    x = tf_attn_block(x, Wc, f"c{bi}_", bm, 1, S * AGG_PREFIX, CAM_DIM, CAM_HEADS, CAM_HEAD_DIM, head_chunk=4)
                x = tf.reshape(tf.slice(tf.reshape(x, [S, AGG_PREFIX, CAM_DIM]), [0, 0, 0], [S, 1, CAM_DIM]), [S, CAM_DIM])
                x = tf_layernorm(x, Wc["trunk_norm_w"], Wc["trunk_norm_b"], meta["cam_trunk_norm_eps"])
                x = tf.nn.gelu(tf.matmul(x, Wc["cb0_w"]) + Wc["cb0_b"], approximate=False)
                raw = tf.matmul(x, Wc["cb2_w"]) + Wc["cb2_b"]
                return {"pose_enc": tf.concat([raw[:, :7], tf.nn.relu(raw[:, 7:]) + 0.01], axis=-1)}
        m = CamHeadTF()
        po = m(tf.constant(refs["cam_reg23"]))["pose_enc"].numpy()
        pc, pm = cos_sim(po, refs["pose"]), float(np.max(np.abs(po - refs["pose"])))
        eager_report["camera_head"] = {"cos_sim": round(pc, 7), "max_abs": round(pm, 6)}
        print(f"[Gate1 VGGT Eager] camera_head : cos={pc:.7f} max_abs={pm:.6f}", flush=True)
        assert pc >= 0.9999 and pm < 5e-3
        shards_report["camera_head"] = _convert_and_gate2(tf, litert_cls, m, m.__call__.get_concrete_function(), bridge_dir / "sm_cam", models_dir, "vggt_camera_head", ("int8",))
        del m
    else:
        class CamP1TF(tf.Module):
            def __init__(self):
                super().__init__()
                self._vars = list(Wc.values())
            @tf.function(input_signature=[tf.TensorSpec(shape=(1, S * AGG_PREFIX, CAM_DIM), dtype=tf.float32, name="cam_reg23")], autograph=False)
            def __call__(self, cam_reg23):
                x = tf_layernorm(cam_reg23, Wc["token_norm_w"], Wc["token_norm_b"], meta["cam_token_norm_eps"])
                for bi in (0, 1):
                    x = tf_attn_block(x, Wc, f"c{bi}_", meta["cam_blocks"][bi], 1, S * AGG_PREFIX, CAM_DIM, CAM_HEADS, CAM_HEAD_DIM, head_chunk=4)
                return {"cam_mid": x}
        class CamP2TF(tf.Module):
            def __init__(self):
                super().__init__()
                self._vars = list(Wc.values())
            @tf.function(input_signature=[tf.TensorSpec(shape=(1, S * AGG_PREFIX, CAM_DIM), dtype=tf.float32, name="cam_mid")], autograph=False)
            def __call__(self, cam_mid):
                x = cam_mid
                for bi in (2, 3):
                    x = tf_attn_block(x, Wc, f"c{bi}_", meta["cam_blocks"][bi], 1, S * AGG_PREFIX, CAM_DIM, CAM_HEADS, CAM_HEAD_DIM, head_chunk=4)
                x = tf.reshape(tf.slice(tf.reshape(x, [S, AGG_PREFIX, CAM_DIM]), [0, 0, 0], [S, 1, CAM_DIM]), [S, CAM_DIM])
                x = tf_layernorm(x, Wc["trunk_norm_w"], Wc["trunk_norm_b"], meta["cam_trunk_norm_eps"])
                x = tf.nn.gelu(tf.matmul(x, Wc["cb0_w"]) + Wc["cb0_b"], approximate=False)
                raw = tf.matmul(x, Wc["cb2_w"]) + Wc["cb2_b"]
                return {"pose_enc": tf.concat([raw[:, :7], tf.nn.relu(raw[:, 7:]) + 0.01], axis=-1)}
        m1 = CamP1TF()
        mid_o = m1(tf.constant(refs["cam_reg23"]))["cam_mid"].numpy()
        c1, d1 = cos_sim(mid_o, refs["cam_mid"]), float(np.max(np.abs(mid_o - refs["cam_mid"])))
        eager_report["camera_head_p1"] = {"cos_sim": round(c1, 7), "max_abs": round(d1, 6)}
        print(f"[Gate1 VGGT Eager] cam_p1      : cos={c1:.7f} max_abs={d1:.6f}", flush=True)
        assert c1 >= 0.9999
        shards_report["camera_head_p1"] = _convert_and_gate2(tf, litert_cls, m1, m1.__call__.get_concrete_function(), bridge_dir / "sm_c1", models_dir, "vggt_camera_head_p1", ("int8",))
        m2 = CamP2TF()
        po = m2(tf.constant(refs["cam_mid"]))["pose_enc"].numpy()
        c2, d2 = cos_sim(po, refs["pose"]), float(np.max(np.abs(po - refs["pose"])))
        eager_report["camera_head_p2"] = {"cos_sim": round(c2, 7), "max_abs": round(d2, 6)}
        print(f"[Gate1 VGGT Eager] cam_p2      : cos={c2:.7f} max_abs={d2:.6f}", flush=True)
        assert c2 >= 0.9999 and d2 < 5e-3
        shards_report["camera_head_p2"] = _convert_and_gate2(tf, litert_cls, m2, m2.__call__.get_concrete_function(), bridge_dir / "sm_c2", models_dir, "vggt_camera_head_p2", ("int8",))
        del m1, m2
    del Wc; gc.collect()

    # 8. dense_head (both INT8 and FP16 so Gate 3 picks smallest passing)
    Wd = load_vars("dense_weights.npz")
    p_ch = meta["dense_proj_out_ch"]
    shuf = int(meta["final_shuffle_factor"])

    def tf_rcu(x, pfx: str):
        h = tf_conv3_zpad(tf.nn.relu(x), Wd[pfx + "c1_w"], Wd[pfx + "c1_b"])
        h = tf_conv3_zpad(tf.nn.relu(h), Wd[pfx + "c2_w"], Wd[pfx + "c2_b"])
        return x + h

    def tf_refine(x, ri: int, size_hw: tuple[int, int], residual=None):
        pfx = f"rf{ri}_"
        out = x if residual is None else (x + tf_rcu(residual, pfx + "rcu1_"))
        out = tf_rcu(out, pfx + "rcu2_")
        if (out.shape[1], out.shape[2]) != size_hw:
            out = tf.compat.v1.image.resize_bilinear(out, list(size_hw), align_corners=True, half_pixel_centers=False)
        return tf.nn.conv2d(out, Wd[pfx + "out_w"], strides=1, padding="VALID") + Wd[pfx + "out_b"]

    class DenseHeadTF(tf.Module):
        def __init__(self):
            super().__init__()
            self._vars = list(Wd.values())
        @tf.function(
            input_signature=[
                tf.TensorSpec(shape=(1, NP, CAM_DIM), dtype=tf.float32, name="tap04"),
                tf.TensorSpec(shape=(1, NP, CAM_DIM), dtype=tf.float32, name="tap11"),
                tf.TensorSpec(shape=(1, NP, CAM_DIM), dtype=tf.float32, name="tap17"),
                tf.TensorSpec(shape=(1, NP, CAM_DIM), dtype=tf.float32, name="tap23"),
            ],
            autograph=False,
        )
        def __call__(self, tap04, tap11, tap17, tap23):
            feats = []
            for fi, tp in enumerate((tap04, tap11, tap17, tap23)):
                x = tf_layernorm(tp, Wd["norm_w"], Wd["norm_b"], meta["dense_norm_eps"])
                x = tf.reshape(x, [1, PH, PW, CAM_DIM])
                x = tf.nn.conv2d(x, Wd[f"proj{fi}_w"], strides=1, padding="VALID") + Wd[f"proj{fi}_b"]
                x = x + Wd[f"uv_proj{fi}"]
                if fi == 0:
                    x = tf.nn.depth_to_space(tf.nn.conv2d(x, Wd["rz0_w"], strides=1, padding="VALID"), block_size=4) + Wd["rz0_b"]
                elif fi == 1:
                    x = tf.nn.depth_to_space(tf.nn.conv2d(x, Wd["rz1_w"], strides=1, padding="VALID"), block_size=2) + Wd["rz1_b"]
                elif fi == 3:
                    x = tf_conv3_zpad(x, Wd["rz3_w"], Wd["rz3_b"], stride=2)
                feats.append(x)
            l1 = tf_conv3_zpad(feats[0], Wd["l1_rn_w"])
            l2 = tf_conv3_zpad(feats[1], Wd["l2_rn_w"])
            l3 = tf_conv3_zpad(feats[2], Wd["l3_rn_w"])
            l4 = tf_conv3_zpad(feats[3], Wd["l4_rn_w"])
            out = tf_refine(l4, 4, (PH, PW), None)
            out = tf_refine(out, 3, (PH * 2, PW * 2), l3)
            out = tf_refine(out, 2, (PH * 4, PW * 4), l2)
            fused = tf_refine(out, 1, (PH * 4, PW * 4), l1)
            fused = fused + Wd["uv_fused"]

            d_log = tf.nn.conv2d(fused, Wd["out_depth_w"], strides=1, padding="VALID") + Wd["out_depth_b"]
            d_log = tf.nn.depth_to_space(d_log, block_size=shuf)
            c_log = tf.nn.conv2d(fused, Wd["out_conf_w"], strides=1, padding="VALID") + Wd["out_conf_b"]
            c_log = tf.nn.depth_to_space(c_log, block_size=shuf)
            return {"depth_and_conf": tf.concat([tf.exp(d_log), 1.0 + tf.exp(c_log)], axis=-1)}

    m = DenseHeadTF()
    d_list, c_list = [], []
    for s in range(S):
        o = m(
            tf.constant(refs["tap04"][s:s+1]),
            tf.constant(refs["tap11"][s:s+1]),
            tf.constant(refs["tap17"][s:s+1]),
            tf.constant(refs["tap23"][s:s+1]),
        )["depth_and_conf"].numpy()[0]
        d_list.append(o[..., 0]); c_list.append(o[..., 1])
    d_arr, c_arr = np.stack(d_list, 0), np.stack(c_list, 0)
    dc, dm = cos_sim(d_arr, refs["depth"]), float(np.max(np.abs(d_arr - refs["depth"])))
    cc = cos_sim(c_arr, refs["conf"])
    eager_report["dense_head"] = {"depth_cos": round(dc, 7), "depth_max_abs": round(dm, 6), "conf_cos": round(cc, 7)}
    print(f"[Gate1 VGGT Eager] dense_head  : depth_cos={dc:.7f} max_abs={dm:.6f} | conf_cos={cc:.7f}", flush=True)
    assert dc >= 0.9999 and cc >= 0.9999
    shards_report["dense_head"] = _convert_and_gate2(
        tf, litert_cls, m, m.__call__.get_concrete_function(), bridge_dir / "sm_dense", models_dir, "vggt_dense_head", ("int8", "fp16")
    )
    del m, Wd; gc.collect()

    tf_summary = {
        "runtime": rt_name,
        "height": H, "width": W, "patch_h": PH, "patch_w": PW,
        "n_patches": NP, "n_dino": ND, "n_tok": NT, "num_views": S,
        "split_camera_head": bool(split_camera_head),
        "eager_vs_pytorch": eager_report,
        "shards": shards_report,
    }
    (bridge_dir / "tf_summary.json").write_text(json.dumps(tf_summary, indent=2))
    print("[VGGT-TF] All shards passed Gates 1 & 2!", flush=True)


def _clean_name(name: str) -> str:
    base = str(name).split(":")[0]
    return base[len("serving_default_"):] if base.startswith("serving_default_") else base


def _run_tflite(litert_cls, model_path: Path, named_inputs: dict[str, np.ndarray], n_threads: int) -> dict[str, np.ndarray]:
    itp = litert_cls(model_path=str(model_path), num_threads=n_threads)
    if hasattr(itp, "get_signature_runner"):
        runner = itp.get_signature_runner("serving_default")
        outs_raw = runner(**{k: np.ascontiguousarray(v, dtype=np.float32) for k, v in named_inputs.items()})
        outs = {k: np.array(v, copy=True) for k, v in outs_raw.items()}
        del runner, itp
        gc.collect()
        return outs
    itp.allocate_tensors()
    in_dets = itp.get_input_details()
    if len(in_dets) == 1 and len(named_inputs) == 1:
        itp.set_tensor(in_dets[0]["index"], np.ascontiguousarray(next(iter(named_inputs.values())), dtype=np.float32))
    else:
        in_map = {_clean_name(d["name"]): d["index"] for d in in_dets}
        for k, v in named_inputs.items():
            assert k in in_map, f"Input {k!r} missing from {list(in_map)} in {model_path.name}"
            itp.set_tensor(in_map[k], np.ascontiguousarray(v, dtype=np.float32))
    itp.invoke()
    outs = {_clean_name(od["name"]): itp.get_tensor(od["index"]).copy() for od in itp.get_output_details()}
    del itp
    gc.collect()
    return outs


def eval_e2e_phase(bridge_dir: Path, models_dir: Path, output_dir: Path) -> None:
    _, litert_cls, rt_name = _setup_cpu_tf()
    tf_summary = json.loads((bridge_dir / "tf_summary.json").read_text())
    refs_npz = np.load(bridge_dir / "pt_refs.npz")
    refs = {k: refs_npz[k] for k in refs_npz.files}
    refs_npz.close()

    H, W, S = int(tf_summary["height"]), int(tf_summary["width"]), int(tf_summary["num_views"])
    split_cam = bool(tf_summary["split_camera_head"])
    n_threads = min(8, os.cpu_count() or 4)

    # Shared backbone (enc_p1 -> enc_p2 -> agg_s0..s3 -> camera_head)
    t0 = time.perf_counter()
    h_list = [_run_tflite(litert_cls, models_dir / "vggt_enc_p1_int8.tflite", {"image": refs["imgs_nhwc"][s:s+1]}, n_threads)["hidden"] for s in range(S)]
    p_list = [_run_tflite(litert_cls, models_dir / "vggt_enc_p2_int8.tflite", {"hidden": h_list[s]}, n_threads)["patch_tokens"] for s in range(S)]
    patch_tok = np.concatenate(p_list, axis=0)
    o0 = _run_tflite(litert_cls, models_dir / "vggt_agg_s0_l00_04_int8.tflite", {"patch_tokens": patch_tok}, n_threads)
    o1 = _run_tflite(litert_cls, models_dir / "vggt_agg_s1_l05_11_int8.tflite", {"tok_in": o0["tok_out"]}, n_threads)
    o2 = _run_tflite(litert_cls, models_dir / "vggt_agg_s2_l12_17_int8.tflite", {"tok_in": o1["tok_out"]}, n_threads)
    o3 = _run_tflite(litert_cls, models_dir / "vggt_agg_s3_l18_23_int8.tflite", {"tok_in": o2["tok_out"]}, n_threads)
    if not split_cam:
        poses = _run_tflite(litert_cls, models_dir / "vggt_camera_head_int8.tflite", {"cam_reg23": o3["cam_reg23"]}, n_threads)["pose_enc"]
    else:
        cm = _run_tflite(litert_cls, models_dir / "vggt_camera_head_p1_int8.tflite", {"cam_reg23": o3["cam_reg23"]}, n_threads)["cam_mid"]
        poses = _run_tflite(litert_cls, models_dir / "vggt_camera_head_p2_int8.tflite", {"cam_mid": cm}, n_threads)["pose_enc"]
    backbone_s = time.perf_counter() - t0

    taps = {
        "tap04": o0["tap04"],
        "tap11": o1["tap11"],
        "tap17": o2["tap17"],
        "tap23": o3["tap23"],
    }
    ext_ref, _ = pose_enc_to_camera_np(refs["pose"], (H, W))
    ext_got, _ = pose_enc_to_camera_np(poses, (H, W))
    pose_max_err = float(np.max(np.abs(poses - refs["pose"])))
    rot_med_deg = float(np.median(rel_rot_geodesic_deg(ext_got, ext_ref)))
    pose_fin = bool(np.isfinite(poses).all())
    print(f"[Gate3 Backbone] pose_max_err={pose_max_err:.6f} | rel_rot_med={rot_med_deg:.4f} deg | fin={pose_fin} | t={backbone_s:.1f}s", flush=True)

    backbone_mb = sum(
        tf_summary["shards"][k]["int8"]["mb"]
        for k in tf_summary["shards"]
        if k != "dense_head"
    )

    combos: dict[str, Any] = {}
    combo_outputs: dict[str, dict[str, np.ndarray]] = {}
    for dense_tier in ("int8", "fp16"):
        cname = "all_int8" if dense_tier == "int8" else "int8_dense_fp16"
        t_d = time.perf_counter()
        d_list, c_list = [], []
        for s in range(S):
            o_d = _run_tflite(
                litert_cls,
                models_dir / f"vggt_dense_head_{dense_tier}.tflite",
                {k: v[s:s+1] for k, v in taps.items()},
                n_threads,
            )["depth_and_conf"][0]
            d_list.append(o_d[..., 0]); c_list.append(o_d[..., 1])
        depths = np.stack(d_list, axis=0)
        confs = np.stack(c_list, axis=0)
        dense_s = time.perf_counter() - t_d

        all_fin = bool(pose_fin and np.isfinite(depths).all() and np.isfinite(confs).all())
        r_d = float(np.corrcoef(depths.reshape(-1), refs["depth"].reshape(-1))[0, 1])
        abs_rel = float(np.mean(np.abs(depths - refs["depth"]) / np.maximum(refs["depth"], 1e-6)))
        scale_ratio = float(np.median(refs["depth"] / np.maximum(depths, 1e-6)))
        abs_rel_aligned = float(np.mean(np.abs(depths * scale_ratio - refs["depth"]) / np.maximum(refs["depth"], 1e-6)))
        pose_col_max = [round(float(v), 6) for v in np.max(np.abs(poses - refs["pose"]), axis=0)]
        d_cos = cos_sim(depths, refs["depth"])
        c_cos = cos_sim(confs, refs["conf"])
        pts_got = unproject_cam0_np(depths, poses)
        pts_ref = unproject_cam0_np(refs["depth"], refs["pose"])
        unproj_cos = cos_sim(pts_got, pts_ref)
        total_mb = round(backbone_mb + tf_summary["shards"]["dense_head"][dense_tier]["mb"], 2)

        passed = (
            all_fin
            and r_d >= 0.99
            and d_cos >= 0.999
            and abs_rel_aligned <= 0.03
            and unproj_cos >= 0.999
            and rot_med_deg <= 1.5
            and pose_max_err < 0.08
        )
        combos[cname] = {
            "dense_tier": dense_tier,
            "total_mb": total_mb,
            "cpu_elapsed_s": round(backbone_s + dense_s, 2),
            "all_finite": all_fin,
            "depth_pearson_r": round(r_d, 6),
            "depth_abs_rel": round(abs_rel, 6),
            "depth_scale_ratio": round(scale_ratio, 6),
            "depth_abs_rel_scale_aligned": round(abs_rel_aligned, 6),
            "depth_cos_sim": round(d_cos, 6),
            "conf_cos_sim": round(c_cos, 6),
            "pose_enc_max_abs_err": round(pose_max_err, 6),
            "pose_col_max_abs": pose_col_max,
            "rel_rot_med_deg": round(rot_med_deg, 4),
            "unproj_cos_sim": round(unproj_cos, 6),
            "passed_gate3": passed,
        }
        combo_outputs[cname] = {"depth": depths, "conf": confs, "pose_enc": poses, "pts_cam0": pts_got}
        print(
            f"[Gate3 VGGT {cname:16s}] {total_mb:7.2f} MB | r={r_d:.6f} | abs_rel_raw={abs_rel*100:.2f}% | "
            f"abs_rel_aln={abs_rel_aligned*100:.2f}% | d_cos={d_cos:.6f} | unproj_cos={unproj_cos:.6f} | "
            f"pose_err={pose_max_err:.5f} | dQ={rot_med_deg:.3f} deg | pass={passed}",
            flush=True,
        )

    passing = [k for k, v in combos.items() if v["passed_gate3"]]
    assert passing, f"Neither combo passed Gate 3! {json.dumps(combos, indent=2)}"
    rec_name = min(passing, key=lambda k: combos[k]["total_mb"])
    rec_dense_tier = combos[rec_name]["dense_tier"]
    rec_files = [tf_summary["shards"][k]["int8"]["file"] for k in tf_summary["shards"] if k != "dense_head"]
    rec_files.append(tf_summary["shards"]["dense_head"][rec_dense_tier]["file"])

    output_dir.mkdir(parents=True, exist_ok=True)
    co = combo_outputs[rec_name]
    np.savez_compressed(
        output_dir / "litert_cpu_ref.npz",
        imgs_nhwc=refs["imgs_nhwc"],
        depth=co["depth"],
        conf=co["conf"],
        pose_enc=co["pose_enc"],
        pt_depth=refs["depth"],
        pt_conf=refs["conf"],
        pt_pose_enc=refs["pose"],
    )
    checksums = {
        "recommended_combo": rec_name,
        "recommended_files": rec_files,
        "height": H, "width": W, "num_views": S,
        "pose_enc": co["pose_enc"].tolist(),
        "depth_medians": [float(np.median(co["depth"][s])) for s in range(S)],
        "depth_p05": [float(np.percentile(co["depth"][s], 5)) for s in range(S)],
        "depth_p95": [float(np.percentile(co["depth"][s], 95)) for s in range(S)],
        "conf_medians": [float(np.median(co["conf"][s])) for s in range(S)],
        "unproj_center_cam0": [np.median(co["pts_cam0"][s].reshape(-1, 3), axis=0).tolist() for s in range(S)],
    }
    (output_dir / "vggt_omega_ref_checksums.json").write_text(json.dumps(checksums, indent=2))

    report = {
        **tf_summary,
        "recommended_combo": rec_name,
        "recommended_dense_tier": rec_dense_tier,
        "recommended_files": rec_files,
        "recommended_total_mb": combos[rec_name]["total_mb"],
        "combos": combos,
        "all_gates_passed": True,
    }
    (output_dir / "vggt_omega_litert_export_report.json").write_text(json.dumps(report, indent=2))
    print(f"[VGGT-LiteRT] RECOMMENDED: {rec_name} ({combos[rec_name]['total_mb']} MB, {len(rec_files)} shards)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["all", "extract_pt", "export_tf", "eval_e2e"], default="all")
    parser.add_argument("--ckpt", type=Path, required=False, default=REPO_ROOT / "checkpoints/vggt_omega_1b_512.pt")
    parser.add_argument("--sample-dir", type=Path, default=REPO_ROOT / "web/sample_frames")
    parser.add_argument("--bridge-dir", type=Path, default=Path("/tmp/vggt_litert_bridge"))
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "outputs/litert_models")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs/litert_reports")
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--width", type=int, default=288)
    parser.add_argument("--num-views", type=int, default=4)
    parser.add_argument("--split-camera-head", action="store_true")
    args = parser.parse_args()

    if args.phase == "extract_pt":
        extract_pt_phase(args.ckpt, args.sample_dir, args.bridge_dir, args.height, args.width, args.num_views)
    elif args.phase == "export_tf":
        export_tf_phase(args.bridge_dir, args.models_dir, args.output_dir, args.split_camera_head)
    elif args.phase == "eval_e2e":
        eval_e2e_phase(args.bridge_dir, args.models_dir, args.output_dir)
    else:
        script = str(Path(__file__).resolve())
        subprocess.run(
            [sys.executable, script, "--phase", "extract_pt",
             "--ckpt", str(args.ckpt), "--sample-dir", str(args.sample_dir),
             "--bridge-dir", str(args.bridge_dir),
             "--height", str(args.height), "--width", str(args.width), "--num-views", str(args.num_views)],
            check=True,
        )
        tf_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
        for ph in ("export_tf", "eval_e2e"):
            cmd = [sys.executable, script, "--phase", ph,
                   "--bridge-dir", str(args.bridge_dir),
                   "--models-dir", str(args.models_dir),
                   "--output-dir", str(args.output_dir)]
            if ph == "export_tf" and args.split_camera_head:
                cmd.append("--split-camera-head")
            subprocess.run(cmd, env=tf_env, check=True)


if __name__ == "__main__":
    main()

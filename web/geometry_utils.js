/**
 * Pure ESM geometry, camera decoding, parity, and PLY/GLB export helpers
 * for VGGT-Omega 1B-512 LiteRT WebGPU (S=4 views, 224x288 balanced 4:3).
 *
 * Matches vggt_omega/utils/rotation.py (XYZW scalar-last quaternion)
 * and vggt_omega/utils/pose_enc.py bit-for-bit.
 */

export const MODEL_H = 224;
export const MODEL_W = 288;
export const NUM_VIEWS = 4;

/**
 * Center-crop an image/ImageBitmap to exact 4:3 and resize to 288x224,
 * returning Float32Array [H*W*3] in [0, 1] sRGB NHWC.
 */
export function cropAndResizeTo224x288(source, targetW = MODEL_W, targetH = MODEL_H) {
  const srcW = source.naturalWidth || source.width;
  const srcH = source.naturalHeight || source.height;
  const targetRatio = targetW / targetH;
  const srcRatio = srcW / Math.max(srcH, 1);

  let sx = 0, sy = 0, sw = srcW, sh = srcH;
  if (srcRatio > targetRatio) {
    sw = Math.round(srcH * targetRatio);
    sx = Math.floor((srcW - sw) / 2);
  } else if (srcRatio < targetRatio) {
    sh = Math.round(srcW / targetRatio);
    sy = Math.floor((srcH - sh) / 2);
  }

  const canvas = document.createElement("canvas");
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(source, sx, sy, sw, sh, 0, 0, targetW, targetH);

  const rgba = ctx.getImageData(0, 0, targetW, targetH).data;
  const out = new Float32Array(targetH * targetW * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    out[j] = rgba[i] / 255.0;
    out[j + 1] = rgba[i + 1] / 255.0;
    out[j + 2] = rgba[i + 2] / 255.0;
  }
  return out;
}

/**
 * Decode 9D pose_enc [T, tx, ty, tz, qx, qy, qz, qw, fov_h, fov_w]
 * into OpenCV world-to-cam extrinsics (R, t) and pinhole intrinsics (fx, fy, cx, cy).
 */
export function poseEncToCamera(poseEncFlat, numViews, h = MODEL_H, w = MODEL_W) {
  const cams = [];
  for (let s = 0; s < numViews; s++) {
    const o = s * 9;
    const tx = poseEncFlat[o];
    const ty = poseEncFlat[o + 1];
    const tz = poseEncFlat[o + 2];
    const i = poseEncFlat[o + 3];
    const j = poseEncFlat[o + 4];
    const k = poseEncFlat[o + 5];
    const r = poseEncFlat[o + 6];
    const fovH = Math.min(Math.max(poseEncFlat[o + 7], 1e-3), Math.PI - 1e-3);
    const fovW = Math.min(Math.max(poseEncFlat[o + 8], 1e-3), Math.PI - 1e-3);

    const twoS = 2.0 / Math.max(i * i + j * j + k * k + r * r, 1e-12);
    const R = [
      [1 - twoS * (j * j + k * k), twoS * (i * j - k * r), twoS * (i * k + j * r)],
      [twoS * (i * j + k * r), 1 - twoS * (i * i + k * k), twoS * (j * k - i * r)],
      [twoS * (i * k - j * r), twoS * (j * k + i * r), 1 - twoS * (i * i + j * j)],
    ];
    const fx = (w / 2.0) / Math.tan(fovW / 2.0);
    const fy = (h / 2.0) / Math.tan(fovH / 2.0);
    cams.push({ R, t: [tx, ty, tz], fx, fy, cx: w / 2.0, cy: h / 2.0, fovH, fovW });
  }
  return cams;
}

function matVec(R, v) {
  return [
    R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
    R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
    R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
  ];
}

function matTVec(R, v) {
  return [
    R[0][0] * v[0] + R[1][0] * v[1] + R[2][0] * v[2],
    R[0][1] * v[0] + R[1][1] * v[1] + R[2][1] * v[2],
    R[0][2] * v[0] + R[1][2] * v[1] + R[2][2] * v[2],
  ];
}

/**
 * Unproject multi-view depth maps into Camera-0 frame (OpenCV coords: X right, Y down, Z forward).
 * Also returns Y/Z-flipped OpenGL coords helper in caller for Three.js display.
 */
export function unprojectDepthToCam0(
  depths,
  confs,
  imgsNhwc,
  poseEncFlat,
  numViews = NUM_VIEWS,
  h = MODEL_H,
  w = MODEL_W,
  confPercentile = 35.0,
  maxPoints = 150000
) {
  const cams = poseEncToCamera(poseEncFlat, numViews, h, w);
  const R0 = cams[0].R;
  const t0 = cams[0].t;
  const hw = h * w;
  const totalPx = numViews * hw;

  // Deterministic confidence threshold via sorted subsample
  const sampleStep = Math.max(1, Math.floor(totalPx / 16384));
  const confSamples = [];
  for (let i = 0; i < totalPx; i += sampleStep) {
    const v = confs[i];
    if (Number.isFinite(v)) confSamples.push(v);
  }
  confSamples.sort((a, b) => a - b);
  const pIdx = Math.min(
    confSamples.length - 1,
    Math.max(0, Math.floor((confPercentile / 100.0) * (confSamples.length - 1)))
  );
  const confThr = confSamples.length > 0 ? confSamples[pIdx] : -Infinity;

  const tempPos = [];
  const tempClr = [];
  for (let s = 0; s < numViews; s++) {
    const cam = cams[s];
    const base = s * hw;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = base + y * w + x;
        const d = depths[idx];
        const c = confs[idx];
        if (!Number.isFinite(d) || d <= 0 || !Number.isFinite(c) || c < confThr) continue;

        const pc = [((x - cam.cx) / cam.fx) * d, ((y - cam.cy) / cam.fy) * d, d];
        const pw = matTVec(cam.R, [pc[0] - cam.t[0], pc[1] - cam.t[1], pc[2] - cam.t[2]]);
        const p0 = matVec(R0, pw);
        const px = p0[0] + t0[0];
        const py = p0[1] + t0[1];
        const pz = p0[2] + t0[2];
        if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) continue;

        const ci = (y * w + x) * 3;
        const img = imgsNhwc[s];
        tempPos.push(px, py, pz);
        tempClr.push(
          Math.max(0, Math.min(255, Math.round(img[ci] * 255))),
          Math.max(0, Math.min(255, Math.round(img[ci + 1] * 255))),
          Math.max(0, Math.min(255, Math.round(img[ci + 2] * 255)))
        );
      }
    }
  }

  let count = tempPos.length / 3;
  let positions;
  let colors;
  if (count > maxPoints) {
    const stride = count / maxPoints;
    positions = new Float32Array(maxPoints * 3);
    colors = new Uint8Array(maxPoints * 3);
    for (let k = 0; k < maxPoints; k++) {
      const srcIdx = Math.min(count - 1, Math.floor(k * stride)) * 3;
      positions[k * 3] = tempPos[srcIdx];
      positions[k * 3 + 1] = tempPos[srcIdx + 1];
      positions[k * 3 + 2] = tempPos[srcIdx + 2];
      colors[k * 3] = tempClr[srcIdx];
      colors[k * 3 + 1] = tempClr[srcIdx + 1];
      colors[k * 3 + 2] = tempClr[srcIdx + 2];
    }
    count = maxPoints;
  } else {
    positions = new Float32Array(tempPos);
    colors = new Uint8Array(tempClr);
  }

  const camCenters = [];
  const camDirs = [];
  const camRights = [];
  const camUps = [];
  for (let s = 0; s < numViews; s++) {
    const { R, t } = cams[s];
    const cw = matTVec(R, [-t[0], -t[1], -t[2]]);
    const cc0 = matVec(R0, cw);
    camCenters.push([cc0[0] + t0[0], cc0[1] + t0[1], cc0[2] + t0[2]]);
    camRights.push(matVec(R0, [R[0][0], R[0][1], R[0][2]]));
    camUps.push(matVec(R0, [R[1][0], R[1][1], R[1][2]]));
    camDirs.push(matVec(R0, [R[2][0], R[2][1], R[2][2]]));
  }

  return { positions, colors, count, cams, camCenters, camDirs, camRights, camUps, confThr };
}

export function buildBinaryPly(positions, colors) {
  const n = Math.floor(positions.length / 3);
  const header =
    `ply\nformat binary_little_endian 1.0\nelement vertex ${n}\n` +
    `property float x\nproperty float y\nproperty float z\n` +
    `property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n`;
  const hBytes = new TextEncoder().encode(header);
  const out = new Uint8Array(hBytes.byteLength + n * 15);
  out.set(hBytes, 0);
  const view = new DataView(out.buffer);
  let off = hBytes.byteLength;
  for (let i = 0; i < n; i++) {
    view.setFloat32(off, positions[i * 3], true);
    view.setFloat32(off + 4, positions[i * 3 + 1], true);
    view.setFloat32(off + 8, positions[i * 3 + 2], true);
    out[off + 12] = colors[i * 3];
    out[off + 13] = colors[i * 3 + 1];
    out[off + 14] = colors[i * 3 + 2];
    off += 15;
  }
  return out;
}

/**
 * Standalone glTF 2.0 binary (.glb) POINTS cloud exporter (zero external deps).
 */
export function buildBinaryGlb(positions, colors) {
  const n = Math.floor(positions.length / 3);
  const minP = [Infinity, Infinity, Infinity];
  const maxP = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) {
      const v = positions[i * 3 + c];
      if (v < minP[c]) minP[c] = v;
      if (v > maxP[c]) maxP[c] = v;
    }
  }
  if (n === 0) {
    minP[0] = minP[1] = minP[2] = 0;
    maxP[0] = maxP[1] = maxP[2] = 0;
  }

  const posBytesLen = n * 12;
  const colStride = n * 3;
  const colPad = (4 - (colStride % 4)) % 4;
  const binLen = posBytesLen + colStride + colPad;

  const gltf = {
    asset: { version: "2.0", generator: "vggt-omega-litert-webgpu" },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [
      {
        primitives: [
          {
            attributes: { POSITION: 0, COLOR_0: 1 },
            mode: 0, // POINTS
          },
        ],
      },
    ],
    buffers: [{ byteLength: binLen }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: posBytesLen, target: 34962 },
      { buffer: 0, byteOffset: posBytesLen, byteLength: colStride, target: 34962 },
    ],
    accessors: [
      {
        bufferView: 0,
        componentType: 5126, // FLOAT
        count: n,
        type: "VEC3",
        min: minP,
        max: maxP,
      },
      {
        bufferView: 1,
        componentType: 5121, // UNSIGNED_BYTE
        normalized: true,
        count: n,
        type: "VEC3",
      },
    ],
  };

  let jsonBytes = new TextEncoder().encode(JSON.stringify(gltf));
  const jsonPad = (4 - (jsonBytes.byteLength % 4)) % 4;
  const jsonChunkLen = jsonBytes.byteLength + jsonPad;
  const totalLen = 12 + 8 + jsonChunkLen + 8 + binLen;

  const glb = new Uint8Array(totalLen);
  const dv = new DataView(glb.buffer);
  dv.setUint32(0, 0x46546c67, true); // 'glTF'
  dv.setUint32(4, 2, true);
  dv.setUint32(8, totalLen, true);
  dv.setUint32(12, jsonChunkLen, true);
  dv.setUint32(16, 0x4e4f534a, true); // 'JSON'
  glb.set(jsonBytes, 20);
  for (let i = 0; i < jsonPad; i++) glb[20 + jsonBytes.byteLength + i] = 0x20;

  const binHdrOff = 20 + jsonChunkLen;
  dv.setUint32(binHdrOff, binLen, true);
  dv.setUint32(binHdrOff + 4, 0x004e4942, true); // 'BIN\0'
  const binOff = binHdrOff + 8;
  glb.set(new Uint8Array(positions.buffer, positions.byteOffset, posBytesLen), binOff);
  glb.set(colors.subarray(0, colStride), binOff + posBytesLen);
  return glb;
}

export function cosSim(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) + 1e-12);
}

export function pearsonR(a, b) {
  const n = a.length;
  let sa = 0, sb = 0;
  for (let i = 0; i < n; i++) { sa += a[i]; sb += b[i]; }
  const ma = sa / n, mb = sb / n;
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) {
    const xa = a[i] - ma, xb = b[i] - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  return num / (Math.sqrt(da) * Math.sqrt(db) + 1e-12);
}

export function medianOf(arr) {
  const s = Array.from(arr).filter(Number.isFinite).sort((a, b) => a - b);
  if (s.length === 0) return NaN;
  const m = s.length >> 1;
  return s.length % 2 === 1 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

export function allFinite(arr) {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) return false;
  }
  return true;
}

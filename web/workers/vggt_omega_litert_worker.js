/**
 * Phased 8-shard LiteRT.js (@litertjs/core@2.6.0) WebGPU Worker
 * for VGGT-Omega 1B-512 (S=4 views, 224x288 balanced 4:3).
 *
 * Design rules aligned with official LiteRT.js docs (ai.google.dev/edge/litert/web):
 * - Strictly 1 compiled .tflite shard resident at a time (each <= 204.69 MB < 250 MB WASM32 ceiling).
 * - Uses supportsFeature('jspi'), supportsFeature('relaxedSimd'), isWebGPUSupported().
 * - Passes gpuOptions: { precision } explicitly (enc_p1/enc_p2 default to 'fp32' to prevent
 *   DINOv3 patch_embed FP16 overflow).
 * - Logs compiled.isFullyAccelerated per shard.
 * - Explicit getInputDetails() name binding (handles non-alphabetical tap11, tap04, tap17, tap23).
 * - Exact tensor-shape output matching (immune to flipped SavedModel output ordering on agg_s2/s3).
 * - Deduplicated Set disposal of every Tensor and CompiledModel.
 */

const LITERT_CDN_MODULE = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/+esm";
const LITERT_CDN_WASM = "https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/wasm/";
const CACHE_NAME = "vggt-omega-litert-v1";
const IS_LOCAL = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(self.location?.hostname || "");

const H = 224;
const W = 288;
const S = 4;
const N_PATCHES = 252; // 14 * 18
const N_DINO = 257;    // 5 + 252
const N_TOK = 269;     // 17 + 252
const DIM = 1024;
const CAM_DIM = 2048;
const CAM_SEQ = S * 17; // 68

const SHARDS = [
  { key: "enc_p1", file: "vggt_enc_p1_int8.tflite", group: "enc" },
  { key: "enc_p2", file: "vggt_enc_p2_int8.tflite", group: "enc" },
  { key: "agg_s0", file: "vggt_agg_s0_l00_04_int8.tflite", group: "agg" },
  { key: "agg_s1", file: "vggt_agg_s1_l05_11_int8.tflite", group: "agg" },
  { key: "agg_s2", file: "vggt_agg_s2_l12_17_int8.tflite", group: "agg" },
  { key: "agg_s3", file: "vggt_agg_s3_l18_23_int8.tflite", group: "agg" },
  { key: "camera_head", file: "vggt_camera_head_int8.tflite", group: "head" },
  { key: "dense_head", file: "vggt_dense_head_int8.tflite", group: "dense" },
];

let litert = null;
let runtimeInfo = null;
let initPromise = null;

function postProgress(stage, detail, shardIndex = 0, shardTotal = SHARDS.length, loaded = 0, total = 0, cached = false) {
  self.postMessage({ type: "progress", stage, detail, shardIndex, shardTotal, loaded, total, cached });
}

function safeDel(t) {
  try {
    if (t && !t.deleted && typeof t.delete === "function") t.delete();
  } catch (_) {}
}

function safeDelModel(m) {
  try {
    if (m && !m.deleted && typeof m.delete === "function") m.delete();
  } catch (_) {}
}

function getShape(t) {
  if (Array.isArray(t?.shape)) return t.shape;
  if (t?.shape && typeof t.shape.length === "number") return Array.from(t.shape);
  const dims = t?.type?.layout?.dimensions;
  return dims ? Array.from(dims) : [];
}

function toTensorArray(outs) {
  if (Array.isArray(outs)) return outs;
  if (outs && typeof outs.data === "function") return [outs];
  return Object.values(outs || {});
}

async function readTensorFloat32(t, trackSet) {
  if (typeof t.data === "function") {
    const arr = await t.data();
    return arr instanceof Float32Array ? arr.slice() : new Float32Array(arr);
  }
  const mt = typeof t.moveTo === "function" ? await t.moveTo("wasm") : t;
  trackSet.add(mt);
  const arr = mt.toTypedArray();
  return arr instanceof Float32Array ? arr.slice() : new Float32Array(arr);
}

function resolveInputArg(compiled, namedInputs) {
  const keys = Object.keys(namedInputs);
  if (keys.length === 1) return namedInputs[keys[0]];
  const details = compiled.getInputDetails();
  if (!Array.isArray(details) || details.length !== keys.length) {
    throw new Error(`Input count mismatch: details=${details?.length} keys=[${keys.join(",")}]`);
  }
  const ordered = [];
  const seen = new Set();
  for (const d of details) {
    const clean = String(d?.name || "").split(":")[0].replace(/^serving_default_/, "");
    if (!clean || !(clean in namedInputs) || seen.has(clean)) {
      throw new Error(`Cannot bind input '${d?.name}' (clean='${clean}') against [${keys.join(",")}]`);
    }
    seen.add(clean);
    ordered.push(namedInputs[clean]);
  }
  return ordered;
}

async function ensureLiteRt() {
  if (litert && runtimeInfo) return;
  if (initPromise) return initPromise;
  initPromise = (async () => {
  let modUrl = LITERT_CDN_MODULE;
  let wasmDir = LITERT_CDN_WASM;
  let wasmSource = "cdn";

  if (IS_LOCAL) {
    try {
      const localMod = new URL("../vendor/litertjs/litert_bundle.mjs", self.location.href).href;
      const localWasm = new URL("../vendor/litertjs/wasm/", self.location.href).href;
      const probe = await fetch(new URL("litert_wasm_internal.js", localWasm).href, { method: "HEAD" });
      if (probe.ok) {
        modUrl = localMod;
        wasmDir = localWasm;
        wasmSource = "local_vendor";
      }
    } catch (_) {}
  }

  postProgress("runtime", `Loading @litertjs/core@2.6.0 (${wasmSource})...`);
  litert = await import(modUrl);

  const webgpuSupported = Boolean(litert.isWebGPUSupported());
  const jspiSupported = typeof litert.supportsFeature === "function" ? await litert.supportsFeature("jspi") : false;
  const relaxedSimd = typeof litert.supportsFeature === "function" ? await litert.supportsFeature("relaxedSimd") : false;
  const threadsSupported = typeof litert.supportsFeature === "function" ? await litert.supportsFeature("threads") : false;

  // Warm up WebGPU adapter before loadLiteRt(): in headless Chrome Linux Vulkan,
  // attempt 1 right after page load can transiently return null while attempt 2
  // resolves a hardware GPU adapter (e.g. a discrete NVIDIA or AMD Vulkan GPU).
  let warmedAdapterInfo = null;
  if (typeof navigator !== "undefined" && navigator.gpu) {
    for (let attempt = 1; attempt <= 8; attempt++) {
      try {
        const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        if (ad) {
          if (ad.info) {
            warmedAdapterInfo = {
              vendor: ad.info.vendor || "",
              architecture: ad.info.architecture || "",
              device: ad.info.device || "",
              description: ad.info.description || "",
            };
          }
          break;
        }
      } catch (_) {}
      await new Promise((r) => setTimeout(r, 350));
    }
  }

  // Classic Web Workers resolve Emscripten .wasm fetches against self.location (/workers/);
  // pin Module.locateFile to wasmDir so both local vendor and CDN loads resolve accurately.
  self.Module = Object.assign(self.Module || {}, {
    locateFile: (fileName) => wasmDir + fileName,
  });

  let jspiActive = false;
  try {
    await litert.loadLiteRt(wasmDir, { jspi: jspiSupported });
    jspiActive = jspiSupported;
  } catch (err) {
    console.warn("[worker] loadLiteRt with jspi failed; retrying jspi=false:", err);
    await litert.loadLiteRt(wasmDir, { jspi: false });
    jspiActive = false;
  }

  const gpuDev = typeof litert.getWebGpuDevice === "function" ? litert.getWebGpuDevice() : null;
  let adapterInfo = warmedAdapterInfo;
  if (gpuDev?.adapterInfo && (gpuDev.adapterInfo.vendor || gpuDev.adapterInfo.description)) {
    adapterInfo = {
      vendor: gpuDev.adapterInfo.vendor || "",
      architecture: gpuDev.adapterInfo.architecture || "",
      device: gpuDev.adapterInfo.device || "",
      description: gpuDev.adapterInfo.description || "",
    };
  } else if (!adapterInfo && typeof navigator !== "undefined" && navigator.gpu) {
    try {
      const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (ad?.info) {
        adapterInfo = {
          vendor: ad.info.vendor || "",
          architecture: ad.info.architecture || "",
          device: ad.info.device || "",
          description: ad.info.description || "",
        };
      }
    } catch (_) {}
  }

  runtimeInfo = {
    version: "2.6.0",
    wasmSource,
    webgpuSupported,
    jspiSupported,
    jspiActive,
    relaxedSimd,
    threadsSupported,
    crossOriginIsolated: Boolean(self.crossOriginIsolated),
    adapterInfo,
  };
  })();
  try {
    await initPromise;
  } catch (err) {
    initPromise = null;
    throw err;
  }
}

function resolveShardUrl(file, modelSource, hfRepo) {
  if (modelSource === "hf") {
    return `https://huggingface.co/${hfRepo}/resolve/main/litert/r256_s4/${file}`;
  }
  return new URL(`/models/litert/r256_s4/${file}`, self.location.origin).href;
}

async function fetchCachedShard(url, label, shardIdx) {
  const cache = typeof caches !== "undefined" ? await caches.open(CACHE_NAME) : null;
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = new Uint8Array(await hit.arrayBuffer());
      postProgress("download", `${label} (cached)`, shardIdx, SHARDS.length, buf.byteLength, buf.byteLength, true);
      return { bytes: buf, cached: true };
    }
  }
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} fetching shard ${url}`);
  }
  const total = Number(resp.headers.get("content-length") || 0);
  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastEmit = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastEmit > 120 || (total && loaded >= total)) {
      postProgress("download", label, shardIdx, SHARDS.length, loaded, total, false);
      lastEmit = now;
    }
  }
  const bytes = new Uint8Array(loaded);
  let off = 0;
  for (const ch of chunks) {
    bytes.set(ch, off);
    off += ch.byteLength;
  }
  if (cache) {
    try {
      await cache.put(url, new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch (e) {
      console.warn("[worker] Cache API put skipped:", e?.message || e);
    }
  }
  return { bytes, cached: false };
}

async function compileShard(shardSpec, shardIdx, { modelSource, hfRepo, encPrecision, gpuPrecision, densePrecision = "fp32" }) {
  const precision =
    shardSpec.group === "enc"
      ? encPrecision
      : shardSpec.group === "dense"
        ? densePrecision
        : gpuPrecision;
  const url = resolveShardUrl(shardSpec.file, modelSource, hfRepo);
  const tDl0 = performance.now();
  const { bytes, cached } = await fetchCachedShard(url, shardSpec.file, shardIdx);
  const dlMs = Number((performance.now() - tDl0).toFixed(1));

  postProgress("compile", `Compiling ${shardSpec.file} (${(bytes.byteLength / 1e6).toFixed(1)} MB, ${precision})...`, shardIdx, SHARDS.length);
  const tC0 = performance.now();
  const compiled = await litert.loadAndCompile(bytes, {
    accelerator: "webgpu",
    gpuOptions: { precision },
  });
  const compileMs = Number((performance.now() - tC0).toFixed(1));
  const fullyAccelerated = Boolean(compiled.isFullyAccelerated);
  return {
    compiled,
    meta: {
      key: shardSpec.key,
      file: shardSpec.file,
      mb: Number((bytes.byteLength / 1e6).toFixed(2)),
      cached,
      precision,
      isFullyAccelerated: fullyAccelerated,
      dlMs,
      compileMs,
      inferMs: 0,
    },
  };
}

async function runSingleCall(compiled, namedInputs, outputPicker) {
  const td = new Set();
  try {
    const gpuInputs = {};
    for (const [k, { data, shape }] of Object.entries(namedInputs)) {
      const cpuT = new litert.Tensor(data, shape);
      td.add(cpuT);
      const gpuT = await cpuT.moveTo("webgpu");
      td.add(gpuT);
      safeDel(cpuT);
      gpuInputs[k] = gpuT;
    }
    const rawOuts = toTensorArray(await compiled.run(resolveInputArg(compiled, gpuInputs)));
    rawOuts.forEach((t) => td.add(t));
    for (const t of Object.values(gpuInputs)) safeDel(t);
    return await outputPicker(rawOuts, td);
  } finally {
    for (const t of td) safeDel(t);
  }
}

async function runPipeline(opts) {
  await ensureLiteRt();
  if (!runtimeInfo.webgpuSupported) {
    throw new Error("WebGPU is not supported in this browser/worker context.");
  }

  const {
    framesNhwc,
    modelSource = "local",
    hfRepo = "1kaiser/vggt-omega-jax",
    encPrecision = "fp32",
    gpuPrecision = "fp32",
    densePrecision = "fp32",
  } = opts;
  if (!Array.isArray(framesNhwc) || framesNhwc.length !== S) {
    throw new Error(`Expected exactly ${S} preprocessed 224x288 frames, got ${framesNhwc?.length}`);
  }

  const shardMetrics = [];
  const tPipe0 = performance.now();

  // --- Phase 1a: enc_p1 (4 views) ---
  let hiddens = [];
  {
    const { compiled, meta } = await compileShard(SHARDS[0], 1, { modelSource, hfRepo, encPrecision, gpuPrecision, densePrecision });
    const tI0 = performance.now();
    try {
      for (let s = 0; s < S; s++) {
        postProgress("infer", `enc_p1 view ${s + 1}/${S} (${meta.precision})...`, 1, SHARDS.length);
        const h = await runSingleCall(
          compiled,
          { image: { data: framesNhwc[s], shape: [1, H, W, 3] } },
          async (outs, td) => await readTensorFloat32(outs[0], td)
        );
        hiddens.push(h);
      }
    } finally {
      safeDelModel(compiled);
    }
    meta.inferMs = Number((performance.now() - tI0).toFixed(1));
    shardMetrics.push(meta);
  }

  // --- Phase 1b: enc_p2 (4 views) -> patchTokens [4, 252, 1024] ---
  const patchTokens = new Float32Array(S * N_PATCHES * DIM);
  {
    const { compiled, meta } = await compileShard(SHARDS[1], 2, { modelSource, hfRepo, encPrecision, gpuPrecision, densePrecision });
    const tI0 = performance.now();
    try {
      for (let s = 0; s < S; s++) {
        postProgress("infer", `enc_p2 view ${s + 1}/${S} (${meta.precision})...`, 2, SHARDS.length);
        const p = await runSingleCall(
          compiled,
          { hidden: { data: hiddens[s], shape: [1, N_DINO, DIM] } },
          async (outs, td) => await readTensorFloat32(outs[0], td)
        );
        patchTokens.set(p, s * N_PATCHES * DIM);
      }
    } finally {
      safeDelModel(compiled);
    }
    hiddens = null;
    meta.inferMs = Number((performance.now() - tI0).toFixed(1));
    shardMetrics.push(meta);
  }

  // Helper to split aggregator outputs strictly by tensor shape (immune to output ordering!)
  async function pickAggOutputs(outs, td, expectCamReg = false) {
    let tokOrCam = null;
    let tap = null;
    for (const t of outs) {
      const sh = getShape(t);
      if (sh.length === 3 && sh[1] === N_PATCHES && sh[2] === CAM_DIM) {
        tap = await readTensorFloat32(t, td);
      } else if (!expectCamReg && sh.length === 3 && sh[1] === N_TOK && sh[2] === DIM) {
        tokOrCam = await readTensorFloat32(t, td);
      } else if (expectCamReg && sh.length === 3 && sh[1] === CAM_SEQ && sh[2] === CAM_DIM) {
        tokOrCam = await readTensorFloat32(t, td);
      } else {
        throw new Error(`Unexpected aggregator output shape [${sh.join(",")}]`);
      }
    }
    if (!tokOrCam || !tap) throw new Error("Failed to match aggregator output tensors by shape.");
    return { tokOrCam, tap };
  }

  const taps = {};
  let tok = null;

  // --- Phase 2a: agg_s0 ---
  {
    const { compiled, meta } = await compileShard(SHARDS[2], 3, { modelSource, hfRepo, encPrecision, gpuPrecision, densePrecision });
    const tI0 = performance.now();
    try {
      postProgress("infer", `agg_s0 (layers 0..4, ${meta.precision})...`, 3, SHARDS.length);
      const res = await runSingleCall(
        compiled,
        { patch_tokens: { data: patchTokens, shape: [S, N_PATCHES, DIM] } },
        (outs, td) => pickAggOutputs(outs, td, false)
      );
      tok = res.tokOrCam;
      taps.tap04 = res.tap;
    } finally {
      safeDelModel(compiled);
    }
    meta.inferMs = Number((performance.now() - tI0).toFixed(1));
    shardMetrics.push(meta);
  }

  // --- Phase 2b: agg_s1 ---
  {
    const { compiled, meta } = await compileShard(SHARDS[3], 4, { modelSource, hfRepo, encPrecision, gpuPrecision, densePrecision });
    const tI0 = performance.now();
    try {
      postProgress("infer", `agg_s1 (layers 5..11, ${meta.precision})...`, 4, SHARDS.length);
      const res = await runSingleCall(
        compiled,
        { tok_in: { data: tok, shape: [S, N_TOK, DIM] } },
        (outs, td) => pickAggOutputs(outs, td, false)
      );
      tok = res.tokOrCam;
      taps.tap11 = res.tap;
    } finally {
      safeDelModel(compiled);
    }
    meta.inferMs = Number((performance.now() - tI0).toFixed(1));
    shardMetrics.push(meta);
  }

  // --- Phase 2c: agg_s2 ---
  {
    const { compiled, meta } = await compileShard(SHARDS[4], 5, { modelSource, hfRepo, encPrecision, gpuPrecision, densePrecision });
    const tI0 = performance.now();
    try {
      postProgress("infer", `agg_s2 (layers 12..17, ${meta.precision})...`, 5, SHARDS.length);
      const res = await runSingleCall(
        compiled,
        { tok_in: { data: tok, shape: [S, N_TOK, DIM] } },
        (outs, td) => pickAggOutputs(outs, td, false)
      );
      tok = res.tokOrCam;
      taps.tap17 = res.tap;
    } finally {
      safeDelModel(compiled);
    }
    meta.inferMs = Number((performance.now() - tI0).toFixed(1));
    shardMetrics.push(meta);
  }

  // --- Phase 2d: agg_s3 ---
  let camReg23 = null;
  {
    const { compiled, meta } = await compileShard(SHARDS[5], 6, { modelSource, hfRepo, encPrecision, gpuPrecision, densePrecision });
    const tI0 = performance.now();
    try {
      postProgress("infer", `agg_s3 (layers 18..23, ${meta.precision})...`, 6, SHARDS.length);
      const res = await runSingleCall(
        compiled,
        { tok_in: { data: tok, shape: [S, N_TOK, DIM] } },
        (outs, td) => pickAggOutputs(outs, td, true)
      );
      camReg23 = res.tokOrCam;
      taps.tap23 = res.tap;
    } finally {
      safeDelModel(compiled);
    }
    tok = null;
    meta.inferMs = Number((performance.now() - tI0).toFixed(1));
    shardMetrics.push(meta);
  }

  // --- Phase 3: camera_head ---
  let poses = null;
  {
    const { compiled, meta } = await compileShard(SHARDS[6], 7, { modelSource, hfRepo, encPrecision, gpuPrecision, densePrecision });
    const tI0 = performance.now();
    try {
      postProgress("infer", `camera_head (${meta.precision})...`, 7, SHARDS.length);
      poses = await runSingleCall(
        compiled,
        { cam_reg23: { data: camReg23, shape: [1, CAM_SEQ, CAM_DIM] } },
        async (outs, td) => await readTensorFloat32(outs[0], td)
      );
    } finally {
      safeDelModel(compiled);
    }
    camReg23 = null;
    meta.inferMs = Number((performance.now() - tI0).toFixed(1));
    shardMetrics.push(meta);
  }

  // --- Phase 4: dense_head (4 views) ---
  const depths = new Float32Array(S * H * W);
  const confs = new Float32Array(S * H * W);
  const viewTapLen = N_PATCHES * CAM_DIM;
  {
    const { compiled, meta } = await compileShard(SHARDS[7], 8, { modelSource, hfRepo, encPrecision, gpuPrecision, densePrecision });
    const tI0 = performance.now();
    try {
      for (let s = 0; s < S; s++) {
        postProgress("infer", `dense_head view ${s + 1}/${S} (${meta.precision})...`, 8, SHARDS.length);
        const start = s * viewTapLen;
        const end = start + viewTapLen;
        const dc = await runSingleCall(
          compiled,
          {
            tap04: { data: taps.tap04.slice(start, end), shape: [1, N_PATCHES, CAM_DIM] },
            tap11: { data: taps.tap11.slice(start, end), shape: [1, N_PATCHES, CAM_DIM] },
            tap17: { data: taps.tap17.slice(start, end), shape: [1, N_PATCHES, CAM_DIM] },
            tap23: { data: taps.tap23.slice(start, end), shape: [1, N_PATCHES, CAM_DIM] },
          },
          async (outs, td) => await readTensorFloat32(outs[0], td)
        );
        const outBase = s * H * W;
        for (let p = 0; p < H * W; p++) {
          depths[outBase + p] = dc[p * 2];
          confs[outBase + p] = dc[p * 2 + 1];
        }
      }
    } finally {
      safeDelModel(compiled);
    }
    meta.inferMs = Number((performance.now() - tI0).toFixed(1));
    shardMetrics.push(meta);
  }

  const totalInferMs = Number(shardMetrics.reduce((acc, m) => acc + m.inferMs, 0).toFixed(1));
  const totalCompileMs = Number(shardMetrics.reduce((acc, m) => acc + m.compileMs, 0).toFixed(1));
  const totalWallMs = Number((performance.now() - tPipe0).toFixed(1));

  return {
    depths,
    confs,
    poses,
    shardMetrics,
    runtimeInfo,
    totalInferMs,
    totalCompileMs,
    totalWallMs,
    allFullyAccelerated: shardMetrics.every((m) => m.isFullyAccelerated),
  };
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  try {
    if (msg.type === "clearCache") {
      if (typeof caches !== "undefined") await caches.delete(CACHE_NAME);
      self.postMessage({ type: "cacheCleared" });
      return;
    }
    if (msg.type === "getCapabilities") {
      await ensureLiteRt();
      self.postMessage({ type: "capabilities", runtimeInfo });
      return;
    }
    if (msg.type === "run") {
      const result = await runPipeline(msg);
      self.postMessage(
        { type: "result", ...result },
        [result.depths.buffer, result.confs.buffer, result.poses.buffer]
      );
      return;
    }
  } catch (err) {
    self.postMessage({ type: "error", message: String(err?.stack || err?.message || err) });
  }
};

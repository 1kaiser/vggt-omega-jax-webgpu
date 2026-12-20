import {
  MODEL_H,
  MODEL_W,
  NUM_VIEWS,
  cropAndResizeTo224x288,
  unprojectDepthToCam0,
  buildBinaryPly,
  buildBinaryGlb,
  allFinite,
  medianOf,
} from "./geometry_utils.js";

const IS_LOCAL = /^(localhost|127\.0\.0\.1|\[::1\])$/.test(window.location.hostname || "");
const DEFAULT_HF_REPO = "1kaiser/vggt-omega-jax";
const SAMPLE_URLS = [
  "./sample_frames/frame_00.jpg",
  "./sample_frames/frame_01.jpg",
  "./sample_frames/frame_02.jpg",
  "./sample_frames/frame_03.jpg",
];

const qp = new URLSearchParams(window.location.search);
const initModelSource = qp.get("modelSource") || (IS_LOCAL ? "local" : "hf");
const initHfRepo = qp.get("hfRepo") || DEFAULT_HF_REPO;
const initGpuPrec = qp.get("gpuPrecision") || "fp32";
const initEncPrec = qp.get("encPrecision") || "fp32";
const initDensePrec = qp.get("densePrecision") || "fp32";
const autoRun = qp.get("autorun") === "1";

const el = (id) => document.getElementById(id);
const modelSourceSelect = el("modelSourceSelect");
const encPrecSelect = el("encPrecSelect");
const gpuPrecSelect = el("gpuPrecSelect");
const runBtn = el("runBtn");
const clearCacheBtn = el("clearCacheBtn");
const fileInput = el("fileInput");
const progressBar = el("progressBar");
const statusText = el("statusText");
const summaryText = el("summaryText");
const confSlider = el("confSlider");
const confVal = el("confVal");
const ptSizeSlider = el("ptSizeSlider");
const ptSizeVal = el("ptSizeVal");
const exportPlyBtn = el("exportPlyBtn");
const exportGlbBtn = el("exportGlbBtn");
const shardTableBody = el("shardTableBody");
const gpuBadge = el("gpuBadge");
const jspiBadge = el("jspiBadge");
const accelBadge = el("accelBadge");
const hudLeft = el("hudLeft");

modelSourceSelect.value = initModelSource;
encPrecSelect.value = initEncPrec;
gpuPrecSelect.value = initGpuPrec;

let worker = null;
let THREE = null;
let OrbitControls = null;
let renderer = null;
let scene = null;
let camera = null;
let controls = null;
let cloudObj = null;
let camsGroup = null;

let lastResult = null;
let lastImgsNhwc = null;
let lastCloud = null;
let lastReport = null;
let uploadedFiles = null;

function setStatus(msg, pct = null) {
  statusText.textContent = msg;
  if (pct !== null) progressBar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
}

function getWorker() {
  if (!worker) {
    // Classic worker supports BOTH importScripts() (required by stock @litertjs/core@2.6.0)
    // and dynamic import() for loading the LiteRT ESM bundle from local vendor or CDN.
    worker = new Worker(new URL("./workers/vggt_omega_litert_worker.js", import.meta.url));
  }
  return worker;
}

async function initThree() {
  if (THREE && renderer) return;
  let threeUrl = "https://esm.sh/three@0.170.0";
  let orbitUrl = "https://esm.sh/three@0.170.0/examples/jsm/controls/OrbitControls.js";

  if (IS_LOCAL) {
    try {
      const probe = await fetch("./vendor/three/three.module.js", { method: "HEAD" });
      if (probe.ok) {
        threeUrl = new URL("./vendor/three/three.module.js", window.location.href).href;
        orbitUrl = new URL("./vendor/three/OrbitControls.js", window.location.href).href;
      }
    } catch (_) {}
  }

  THREE = await import(threeUrl);
  const orbMod = await import(orbitUrl);
  OrbitControls = orbMod.OrbitControls;

  const canvas = el("sceneCanvas");
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(48, 1.5, 0.01, 500);
  camera.position.set(0, 0.6, 1.8);

  controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  const grid = new THREE.GridHelper(6, 12, 0x24344d, 0x162233);
  grid.position.y = -0.8;
  scene.add(grid);
  scene.add(new THREE.AxesHelper(0.35));

  camsGroup = new THREE.Group();
  scene.add(camsGroup);

  const resize = () => {
    const parent = canvas.parentElement;
    const w = parent.clientWidth || 900;
    const h = parent.clientHeight || 600;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(h, 1);
    camera.updateProjectionMatrix();
  };
  window.addEventListener("resize", resize);
  resize();

  const animate = () => {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  };
  animate();
}

function renderPointCloud(fitCamera = true) {
  if (!THREE || !lastResult || !lastImgsNhwc) return;
  const confPct = Number(confSlider.value);
  const ptSize = Number(ptSizeSlider.value);

  lastCloud = unprojectDepthToCam0(
    lastResult.depths,
    lastResult.confs,
    lastImgsNhwc,
    lastResult.poses,
    NUM_VIEWS,
    MODEL_H,
    MODEL_W,
    confPct,
    150000
  );

  if (cloudObj) {
    scene.remove(cloudObj);
    cloudObj.geometry.dispose();
    cloudObj.material.dispose();
    cloudObj = null;
  }
  while (camsGroup.children.length > 0) {
    const ch = camsGroup.children.pop();
    if (ch.geometry) ch.geometry.dispose();
    if (ch.material) ch.material.dispose();
  }

  // Flip OpenCV (X right, Y down, Z forward) -> OpenGL (X right, Y up, Z backward)
  const n = lastCloud.count;
  const glPos = new Float32Array(n * 3);
  const glClr = new Float32Array(n * 3);
  let sx = 0, sy = 0, sz = 0;
  for (let i = 0; i < n; i++) {
    const x = lastCloud.positions[i * 3];
    const y = -lastCloud.positions[i * 3 + 1];
    const z = -lastCloud.positions[i * 3 + 2];
    glPos[i * 3] = x;
    glPos[i * 3 + 1] = y;
    glPos[i * 3 + 2] = z;
    sx += x; sy += y; sz += z;
    glClr[i * 3] = lastCloud.colors[i * 3] / 255.0;
    glClr[i * 3 + 1] = lastCloud.colors[i * 3 + 1] / 255.0;
    glClr[i * 3 + 2] = lastCloud.colors[i * 3 + 2] / 255.0;
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(glPos, 3));
  geom.setAttribute("color", new THREE.BufferAttribute(glClr, 3));
  geom.computeBoundingSphere();

  const mat = new THREE.PointsMaterial({ size: ptSize * 0.0045, vertexColors: true, sizeAttenuation: true });
  cloudObj = new THREE.Points(geom, mat);
  scene.add(cloudObj);

  // Draw camera centers & frustum cones in OpenGL coords
  const camColors = [0x38bdf8, 0x34d399, 0xfbbf24, 0xf472b6];
  const trajPts = [];
  const rad = Math.max(0.25, geom.boundingSphere?.radius || 1.0);
  const fScale = rad * 0.14;

  for (let s = 0; s < NUM_VIEWS; s++) {
    const cc = lastCloud.camCenters[s];
    const rr = lastCloud.camRights[s];
    const uu = lastCloud.camUps[s];
    const dd = lastCloud.camDirs[s];
    const toGl = (v) => new THREE.Vector3(v[0], -v[1], -v[2]);
    const C = toGl(cc);
    trajPts.push(C);

    const col = camColors[s % camColors.length];
    const dot = new THREE.Mesh(
      new THREE.SphereGeometry(Math.max(0.012, rad * 0.018), 10, 10),
      new THREE.MeshBasicMaterial({ color: col })
    );
    dot.position.copy(C);
    camsGroup.add(dot);

    const tip = C.clone().addScaledVector(toGl(dd), fScale);
    const rx = toGl(rr).multiplyScalar(fScale * 0.65);
    const uy = toGl(uu).multiplyScalar(fScale * 0.48);
    const c1 = tip.clone().add(rx).add(uy);
    const c2 = tip.clone().sub(rx).add(uy);
    const c3 = tip.clone().sub(rx).sub(uy);
    const c4 = tip.clone().add(rx).sub(uy);
    const segs = [C, c1, C, c2, C, c3, C, c4, c1, c2, c2, c3, c3, c4, c4, c1];
    camsGroup.add(
      new THREE.LineSegments(
        new THREE.BufferGeometry().setFromPoints(segs),
        new THREE.LineBasicMaterial({ color: col })
      )
    );
  }
  camsGroup.add(
    new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(trajPts),
      new THREE.LineBasicMaterial({ color: 0xffffff })
    )
  );

  if (fitCamera && n > 0) {
    const cx = sx / n, cy = sy / n, cz = sz / n;
    controls.target.set(cx, cy, cz);
    camera.position.set(cx + rad * 0.9, cy + rad * 0.55, cz + rad * 1.35);
    camera.near = Math.max(0.005, rad * 0.005);
    camera.far = Math.max(50, rad * 40);
    camera.updateProjectionMatrix();
    controls.update();
  }

  exportPlyBtn.disabled = false;
  exportGlbBtn.disabled = false;
}

async function loadImageFromUrl(url) {
  const im = new Image();
  im.crossOrigin = "anonymous";
  await new Promise((resolve, reject) => {
    im.onload = resolve;
    im.onerror = () => reject(new Error(`Failed to load image: ${url}`));
    im.src = url;
  });
  return im;
}

async function prepareFourFrames() {
  const urls = uploadedFiles && uploadedFiles.length === NUM_VIEWS
    ? uploadedFiles.map((f) => URL.createObjectURL(f))
    : SAMPLE_URLS;
  const imgs = [];
  for (let s = 0; s < NUM_VIEWS; s++) {
    el(`thumb${s}`).src = urls[s];
    const im = await loadImageFromUrl(urls[s]);
    imgs.push(cropAndResizeTo224x288(im, MODEL_W, MODEL_H));
    if (uploadedFiles && uploadedFiles.length === NUM_VIEWS) URL.revokeObjectURL(urls[s]);
  }
  return imgs;
}

function updateTelemetryTable(metrics) {
  shardTableBody.innerHTML = metrics
    .map(
      (m) => `<tr>
        <td>${m.key}</td>
        <td>${m.precision}</td>
        <td class="${m.isFullyAccelerated ? "ok-txt" : "bad-txt"}">${m.isFullyAccelerated ? "YES" : "NO"}</td>
        <td class="num">${(m.compileMs / 1000).toFixed(1)}s</td>
        <td class="num">${(m.inferMs / 1000).toFixed(2)}s</td>
      </tr>`
    )
    .join("");
  const okCount = metrics.filter((m) => m.isFullyAccelerated).length;
  accelBadge.textContent = `Shards: ${okCount}/${metrics.length}`;
  accelBadge.className = `badge ${okCount === metrics.length ? "ok" : "bad"}`;
}

async function fetchParityChecksums(modelSource, hfRepo) {
  const url = modelSource === "hf"
    ? `https://huggingface.co/${hfRepo}/resolve/main/litert/r256_s4/vggt_omega_ref_checksums.json`
    : `/models/litert/r256_s4/vggt_omega_ref_checksums.json`;
  try {
    const r = await fetch(url);
    if (!r.ok) return null;
    return await r.json();
  } catch (_) {
    return null;
  }
}

function computeChecksumParity(result, ref) {
  if (!ref) return null;
  let poseMaxAbs = 0;
  for (let s = 0; s < NUM_VIEWS; s++) {
    for (let k = 0; k < 9; k++) {
      const diff = Math.abs(result.poses[s * 9 + k] - ref.pose_enc[s][k]);
      if (diff > poseMaxAbs) poseMaxAbs = diff;
    }
  }
  const hw = MODEL_H * MODEL_W;
  let depthMedMaxRel = 0;
  const depthMedians = [];
  for (let s = 0; s < NUM_VIEWS; s++) {
    const med = medianOf(result.depths.subarray(s * hw, (s + 1) * hw));
    depthMedians.push(Number(med.toFixed(6)));
    const rel = Math.abs(med - ref.depth_medians[s]) / Math.max(Math.abs(ref.depth_medians[s]), 1e-6);
    if (rel > depthMedMaxRel) depthMedMaxRel = rel;
  }
  return {
    pose_enc_max_abs_err: Number(poseMaxAbs.toFixed(6)),
    depth_med_max_rel_err: Number(depthMedMaxRel.toFixed(6)),
    depth_medians: depthMedians,
  };
}

function renderBadges(rt) {
  if (!rt) return;
  const desc = rt.adapterInfo?.description || rt.adapterInfo?.device || rt.adapterInfo?.vendor || "unknown";
  gpuBadge.textContent = rt.webgpuSupported ? `WebGPU: ${desc.slice(0, 26)}` : "WebGPU: UNAVAILABLE";
  gpuBadge.className = `badge ${rt.webgpuSupported ? "ok" : "bad"}`;
  jspiBadge.textContent = `JSPI: ${rt.jspiActive ? "on" : "off"}`;
  jspiBadge.className = `badge ${rt.jspiActive ? "ok" : ""}`;
}

async function runInference(overrides = {}) {
  window.__vggtDone = false;
  window.__vggtError = null;
  runBtn.disabled = true;

  const modelSource = overrides.modelSource || modelSourceSelect.value;
  const hfRepo = overrides.hfRepo || initHfRepo;
  const encPrecision = overrides.encPrecision || encPrecSelect.value;
  const gpuPrecision = overrides.gpuPrecision || gpuPrecSelect.value;
  const densePrecision = overrides.densePrecision || initDensePrec;

  try {
    await initThree();
    if (Array.isArray(overrides.framesNhwc) && overrides.framesNhwc.length === NUM_VIEWS) {
      setStatus("Using provided exact float32 frames (4x224x288x3)...", 2);
      lastImgsNhwc = overrides.framesNhwc.map((f) => (f instanceof Float32Array ? f : Float32Array.from(f)));
    } else {
      setStatus("Preprocessing 4 frames (4:3 center crop -> 224x288)...", 2);
      lastImgsNhwc = await prepareFourFrames();
    }

    const w = getWorker();
    const res = await new Promise((resolve, reject) => {
      w.onmessage = (ev) => {
        const d = ev.data || {};
        if (d.type === "progress") {
          const base = ((Math.max(1, d.shardIndex) - 1) / Math.max(1, d.shardTotal)) * 100;
          const frac = d.total > 0 ? Math.min(1, d.loaded / d.total) : 0.5;
          const pct = d.stage === "download"
            ? base + frac * (100 / Math.max(1, d.shardTotal)) * 0.45
            : d.stage === "compile"
              ? base + (100 / Math.max(1, d.shardTotal)) * 0.65
              : base + (100 / Math.max(1, d.shardTotal)) * 0.9;
          const mbStr = d.stage === "download" && d.total > 0
            ? ` (${(d.loaded / 1e6).toFixed(0)}/${(d.total / 1e6).toFixed(0)} MB)`
            : "";
          setStatus(`[${d.shardIndex}/${d.shardTotal}] ${d.detail}${mbStr}`, pct);
        } else if (d.type === "result") {
          resolve(d);
        } else if (d.type === "error") {
          reject(new Error(d.message));
        }
      };
      w.onerror = (err) => reject(new Error(err.message || "Worker error"));
      w.postMessage({
        type: "run",
        framesNhwc: lastImgsNhwc,
        modelSource,
        hfRepo,
        encPrecision,
        gpuPrecision,
        densePrecision,
      });
    });

    lastResult = res;
    renderBadges(res.runtimeInfo);
    updateTelemetryTable(res.shardMetrics);
    renderPointCloud(true);

    // Wait 2 animation frames so WebGL canvas is freshly painted
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const canvasDataUrl = el("sceneCanvas").toDataURL("image/png");

    const refChecksums = await fetchParityChecksums(modelSource, hfRepo);
    const parity = computeChecksumParity(res, refChecksums);
    const fin = allFinite(res.depths) && allFinite(res.confs) && allFinite(res.poses);

    lastReport = {
      model: "VGGT-Omega-1B-512-LiteRT-r256-s4",
      model_source: modelSource,
      hf_repo: hfRepo,
      enc_precision: encPrecision,
      gpu_precision: gpuPrecision,
      runtime_info: res.runtimeInfo,
      all_fully_accelerated: res.allFullyAccelerated,
      all_finite: fin,
      total_infer_ms: res.totalInferMs,
      total_compile_ms: res.totalCompileMs,
      total_wall_ms: res.totalWallMs,
      point_count: lastCloud.count,
      shards: res.shardMetrics,
      parity_vs_cpu_litert: parity,
      canvasDataUrl,
    };

    // Expose raw Float32 outputs for exact full-tensor verification by Playwright
    window.__vggtRawOutputs = {
      depths: Array.from(res.depths),
      confs: Array.from(res.confs),
      poses: Array.from(res.poses),
    };
    window.__vggtReport = lastReport;
    window.__vggtDone = true;

    const pInfo = parity
      ? ` · poseErr=${parity.pose_enc_max_abs_err} · dMedRel=${(parity.depth_med_max_rel_err * 100).toFixed(2)}%`
      : "";
    setStatus(`Done! ${lastCloud.count.toLocaleString()} pts · infer ${(res.totalInferMs / 1000).toFixed(2)}s`, 100);
    summaryText.textContent =
      `Finite=${fin} · FullyGPU=${res.allFullyAccelerated} · Compile ${(res.totalCompileMs / 1000).toFixed(1)}s · ` +
      `Infer ${(res.totalInferMs / 1000).toFixed(2)}s${pInfo}`;
    hudLeft.innerHTML =
      `<strong>VGGT-Omega 1B-512</strong> · ${lastCloud.count.toLocaleString()} pts · ` +
      `${res.allFullyAccelerated ? '<span class="ok-txt">8/8 WebGPU</span>' : '<span class="bad-txt">Partial</span>'} · ` +
      `enc=${encPrecision}, agg=${gpuPrecision}, dense=${densePrecision} · infer ${(res.totalInferMs / 1000).toFixed(2)}s`;
    return lastReport;
  } catch (err) {
    window.__vggtError = String(err?.stack || err?.message || err);
    setStatus(`ERROR: ${err.message || err}`);
    hudLeft.innerHTML = `<strong>VGGT-Omega 1B-512</strong> · <span class="bad-txt">Error</span>`;
    throw err;
  } finally {
    runBtn.disabled = false;
  }
}

function downloadBytes(bytes, filename, mime) {
  const blob = new Blob([bytes], { type: mime });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

runBtn.addEventListener("click", () => runInference().catch(console.error));
clearCacheBtn.addEventListener("click", () => {
  const w = getWorker();
  w.postMessage({ type: "clearCache" });
  setStatus("Cleared Browser Cache API (vggt-omega-litert-v1).", 0);
});
fileInput.addEventListener("change", () => {
  const files = Array.from(fileInput.files || []).slice(0, NUM_VIEWS);
  if (files.length === NUM_VIEWS) {
    uploadedFiles = files;
    files.forEach((f, i) => {
      el(`thumb${i}`).src = URL.createObjectURL(f);
    });
    runBtn.textContent = "Run 4 Uploaded Frames";
  }
});
confSlider.addEventListener("input", () => {
  confVal.textContent = `p${confSlider.value}`;
  renderPointCloud(false);
});
ptSizeSlider.addEventListener("input", () => {
  ptSizeVal.textContent = Number(ptSizeSlider.value).toFixed(1);
  if (cloudObj) cloudObj.material.size = Number(ptSizeSlider.value) * 0.0045;
});
exportPlyBtn.addEventListener("click", () => {
  if (!lastCloud) return;
  downloadBytes(buildBinaryPly(lastCloud.positions, lastCloud.colors), "vggt_omega_r256_s4.ply", "application/octet-stream");
});
exportGlbBtn.addEventListener("click", () => {
  if (!lastCloud) return;
  downloadBytes(buildBinaryGlb(lastCloud.positions, lastCloud.colors), "vggt_omega_r256_s4.glb", "model/gltf-binary");
});

window.VGGT_OMEGA_AGENT_API = {
  version: "1.0.0",
  skillUrl: "../skills/vggt-omega-litert-webgpu/SKILL.md",
  getCapabilities: () =>
    new Promise((resolve, reject) => {
      const w = getWorker();
      const onMsg = (ev) => {
        if (ev.data?.type === "capabilities") {
          w.removeEventListener("message", onMsg);
          renderBadges(ev.data.runtimeInfo);
          resolve(ev.data.runtimeInfo);
        } else if (ev.data?.type === "error") {
          w.removeEventListener("message", onMsg);
          reject(new Error(ev.data.message));
        }
      };
      w.addEventListener("message", onMsg);
      w.postMessage({ type: "getCapabilities" });
    }),
  run: (opts) => runInference(opts),
  getReport: () => lastReport,
  exportPointCloudPly: () => (lastCloud ? buildBinaryPly(lastCloud.positions, lastCloud.colors) : null),
  exportPointCloudGlb: () => (lastCloud ? buildBinaryGlb(lastCloud.positions, lastCloud.colors) : null),
  clearModelCache: () =>
    new Promise((resolve) => {
      const w = getWorker();
      const onMsg = (ev) => {
        if (ev.data?.type === "cacheCleared") {
          w.removeEventListener("message", onMsg);
          resolve(true);
        }
      };
      w.addEventListener("message", onMsg);
      w.postMessage({ type: "clearCache" });
    }),
};

// Boot Three.js and probe WebGPU capabilities immediately
initThree().catch(console.error);
window.VGGT_OMEGA_AGENT_API.getCapabilities().catch((e) => {
  gpuBadge.textContent = "WebGPU: probe error";
  console.warn(e);
});
if (autoRun) {
  runInference().catch(console.error);
}

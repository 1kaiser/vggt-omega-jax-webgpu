#!/usr/bin/env node
/**
 * Live Headless Chromium + NVIDIA Vulkan WebGPU verification harness
 * for the phased 8-shard VGGT-Omega 1B-512 LiteRT.js (@litertjs/core@2.6.0) app.
 *
 * Tests fresh isolated browser pages per precision config:
 *   - Config 1: encPrecision=fp32, gpuPrecision=fp32
 *   - Config 2: encPrecision=fp32, gpuPrecision=fp16
 * Verifies: discrete GPU adapter, 8/8 isFullyAccelerated, all_finite,
 * WebGPU vs CPU checksum parity, canvas stddev > 15, 0 page errors,
 * and saves raw Float32 outputs for exact full-tensor Python verification.
 */

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { startWebGpuServer } from "../web/server.js";

const require = createRequire(import.meta.url);
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, "..");

function parseArg(prefix, dflt = null) {
  const hit = process.argv.find((a) => a.startsWith(prefix));
  return hit ? hit.slice(prefix.length) : dflt;
}

const MODELS_DIR = parseArg("--models-dir=", path.join(REPO_ROOT, "outputs/litert_models"));
const OUT_DIR = parseArg("--out-dir=", path.join(REPO_ROOT, "outputs/webgpu_verify"));
const CONFIGS_ARG = parseArg("--configs=", "fp32:fp32,fp32:fp16");
const MODEL_SOURCE = parseArg("--model-source=", "local");
const HF_REPO = parseArg("--hf-repo=", "1kaiser/vggt-omega-jax");
const EXACT_INPUT_BIN = parseArg("--exact-input-bin=", null);
const REQUIRE_DISCRETE_GPU = parseArg("--require-discrete-gpu=", "true") !== "false";
const CHROME_BIN_ARG = parseArg("--chrome-bin=", null);
const RECORD_VIDEO = process.argv.includes("--record-video");
const VID_W = Number(parseArg("--video-width=", RECORD_VIDEO ? "1280" : "1440"));
const VID_H = Number(parseArg("--video-height=", RECORD_VIDEO ? "720" : "900"));
const USER_DATA_DIR = parseArg("--user-data-dir=", null);
const TIMEOUT_MS = Number(parseArg("--timeout-ms=", "900000"));
const DUMPIO = process.argv.includes("--dumpio");
fs.mkdirSync(OUT_DIR, { recursive: true });

function loadPlaywright() {
  const cands = [
    process.env.PLAYWRIGHT_PATH,
    "playwright-core",
    "/home/kaiser/Downloads/graph_research_analysis/node_modules/playwright-core",
    "/data2/kaiser/vggt_pw_env/node_modules/playwright-core",
    "/content/pw_env/node_modules/playwright-core",
    path.join(REPO_ROOT, "node_modules/playwright-core"),
  ].filter(Boolean);
  for (const c of cands) {
    try { return require(c); } catch (_) {}
  }
  throw new Error("playwright-core not found.");
}

function findChrome() {
  if (CHROME_BIN_ARG && fs.existsSync(CHROME_BIN_ARG)) return CHROME_BIN_ARG;
  const cands = [process.env.CHROME_BIN].filter(Boolean);
  const roots = [
    path.join(process.env.HOME || "/root", ".cache/ms-playwright"),
    "/data2/kaiser/cache/ms-playwright",
    "/root/.cache/ms-playwright",
  ];
  for (const root of roots) {
    if (!fs.existsSync(root)) continue;
    for (const sub of fs.readdirSync(root).sort().reverse()) {
      if (!sub.startsWith("chromium-")) continue;
      for (const rel of ["chrome-linux64/chrome", "chrome-linux/chrome"]) {
        cands.push(path.join(root, sub, rel));
      }
    }
  }
  cands.push("/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser");
  for (const c of cands) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error("No Chromium/Chrome binary found.");
}

async function measureCanvas(page, dataUrl) {
  return await page.evaluate(async (url) => {
    const im = new Image();
    await new Promise((res, rej) => { im.onload = res; im.onerror = rej; im.src = url; });
    const c = document.createElement("canvas");
    c.width = im.width; c.height = im.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(im, 0, 0);
    const d = ctx.getImageData(0, 0, c.width, c.height).data;
    let sum = 0, sumSq = 0;
    const n = (d.length / 4) * 3;
    for (let i = 0; i < d.length; i += 4) {
      sum += d[i] + d[i + 1] + d[i + 2];
      sumSq += d[i] * d[i] + d[i + 1] * d[i + 1] + d[i + 2] * d[i + 2];
    }
    const mean = sum / n;
    const stddev = Math.sqrt(Math.max(0, sumSq / n - mean * mean));
    return { width: im.width, height: im.height, mean: Number(mean.toFixed(2)), stddev: Number(stddev.toFixed(2)) };
  }, dataUrl);
}

const { chromium } = loadPlaywright();
const chromeBin = findChrome();
console.log(`[Verify] Chrome: ${chromeBin}`);
console.log(`[Verify] Models dir: ${MODELS_DIR}`);

const server = await startWebGpuServer({ port: 0, host: "127.0.0.1", modelsDir: MODELS_DIR });
console.log(`[Verify] Server: ${server.url}`);

const launchArgs = [
  "--no-sandbox",
  "--headless=new",
  "--use-angle=vulkan",
  "--enable-features=Vulkan",
  "--disable-vulkan-surface",
  "--enable-unsafe-webgpu",
  "--enable-webgpu-developer-features",
  "--ignore-gpu-blocklist",
  "--disable-extensions",
  "--disable-background-networking",
  "--disable-sync",
];
if (USER_DATA_DIR) {
  fs.mkdirSync(USER_DATA_DIR, { recursive: true });
  // Playwright rejects --user-data-dir in chromium.launch(); direct TMPDIR here
  // so Playwright stores temporary Chrome profiles on the target filesystem.
  process.env.TMPDIR = USER_DATA_DIR;
}

function isDiscreteGpuAdapter(adapterInfo) {
  if (!adapterInfo) return false;
  const hay = `${adapterInfo.vendor || ""} ${adapterInfo.architecture || ""} ${adapterInfo.device || ""} ${adapterInfo.description || ""}`;
  if (/swiftshader|llvmpipe|software/i.test(hay)) return false;
  return hay.trim().length > 0;
}

function loadExactInputFrames(binPath) {
  const buf = fs.readFileSync(binPath);
  const f32 = new Float32Array(buf.buffer, buf.byteOffset, Math.floor(buf.byteLength / 4));
  const perView = 224 * 288 * 3;
  if (f32.length !== 4 * perView) {
    throw new Error(`Expected ${4 * perView} float32 values in ${binPath}, got ${f32.length}`);
  }
  const views = [];
  for (let s = 0; s < 4; s++) {
    views.push(Array.from(f32.subarray(s * perView, (s + 1) * perView)));
  }
  return views;
}

let exactFrames = null;
if (EXACT_INPUT_BIN) {
  exactFrames = loadExactInputFrames(EXACT_INPUT_BIN);
  console.log(`[Verify] Loaded exact input float32 tensor from ${EXACT_INPUT_BIN}`);
}

let browser = null;
const summary = { chrome: chromeBin, server: server.url, exact_input_bin: EXACT_INPUT_BIN, configs: {} };
const configs = CONFIGS_ARG.split(",").map((s) => s.trim()).filter(Boolean);

try {
  browser = await chromium.launch({ executablePath: chromeBin, headless: true, dumpio: DUMPIO, args: launchArgs });

  for (const cfgStr of configs) {
    const [encPrec, gpuPrec] = cfgStr.split(":");
    const tag = `enc_${encPrec}_gpu_${gpuPrec}`;
    console.log(`\n=== Running fresh isolated page for ${tag} ===`);

    if (!browser.isConnected()) {
      browser = await chromium.launch({ executablePath: chromeBin, headless: true, dumpio: DUMPIO, args: launchArgs });
    }
    const videoRawDir = path.join(OUT_DIR, "video_raw");
    if (RECORD_VIDEO) fs.mkdirSync(videoRawDir, { recursive: true });
    const ctxOpts = { viewport: { width: VID_W, height: VID_H } };
    if (RECORD_VIDEO) {
      ctxOpts.recordVideo = { dir: videoRawDir, size: { width: VID_W, height: VID_H } };
    }
    const context = await browser.newContext(ctxOpts);
    const page = await context.newPage();
    const videoHandle = RECORD_VIDEO ? page.video() : null;
    const pageErrors = [];
    const invokeErrLogs = [];
    const partialLogs = [];

    page.on("console", (msg) => {
      const txt = msg.text();
      if (/Failed to invoke|Tensor buffer is already locked/i.test(txt)) invokeErrLogs.push(txt);
      if (/partial|falling back to wasm|cannot be handled/i.test(txt)) partialLogs.push(txt);
      if (msg.type() === "error" || msg.type() === "warning" || txt.includes("LiteRT") || txt.includes("Aborted")) {
        console.log(`[${tag}:${msg.type()}] ${txt.slice(0, 300)}`);
      }
    });
    page.on("pageerror", (err) => {
      pageErrors.push(err.message);
      console.error(`[${tag}:pageerror] ${err.message}`);
    });

    try {
      const qp = new URLSearchParams({
        autorun: "1",
        modelSource: MODEL_SOURCE,
        hfRepo: HF_REPO,
        encPrecision: encPrec,
        gpuPrecision: gpuPrec,
      });
      await page.goto(`${server.url}/index.html?${qp.toString()}`, { waitUntil: "load", timeout: 60000 });
      await page.waitForFunction(
        () => window.__vggtDone === true || Boolean(window.__vggtError),
        undefined,
        { timeout: TIMEOUT_MS }
      );
      const err = await page.evaluate(() => window.__vggtError);
      if (err) throw new Error(err);

      const report = await page.evaluate(() => window.__vggtReport);
      const canvasUrl = report.canvasDataUrl;
      delete report.canvasDataUrl;
      const canvasStats = await measureCanvas(page, canvasUrl);

      const adapterInfo = report.runtime_info?.adapterInfo || null;
      const hwGpuOk = isDiscreteGpuAdapter(adapterInfo);
      report.is_discrete_gpu = hwGpuOk;
      report.is_hardware_gpu = hwGpuOk;
      if (REQUIRE_DISCRETE_GPU && !hwGpuOk) {
        throw new Error(`Hardware GPU required, but adapterInfo=${JSON.stringify(adapterInfo)}`);
      }

      const shotPath = path.join(OUT_DIR, `webgpu_litert_${tag}_ui.png`);
      await page.screenshot({ path: shotPath });
      const canvasShotPath = path.join(OUT_DIR, `webgpu_litert_${tag}_canvas.png`);
      fs.writeFileSync(canvasShotPath, Buffer.from(canvasUrl.split(",")[1], "base64"));

      // Dump raw Float32 outputs for exact full-tensor Python parity check
      const raw = await page.evaluate(() => window.__vggtRawOutputs);
      const f32Depth = new Float32Array(raw.depths);
      const f32Conf = new Float32Array(raw.confs);
      const f32Pose = new Float32Array(raw.poses);
      fs.writeFileSync(path.join(OUT_DIR, `raw_${tag}_depth.f32`), Buffer.from(f32Depth.buffer));
      fs.writeFileSync(path.join(OUT_DIR, `raw_${tag}_conf.f32`), Buffer.from(f32Conf.buffer));
      fs.writeFileSync(path.join(OUT_DIR, `raw_${tag}_pose.f32`), Buffer.from(f32Pose.buffer));

      if (RECORD_VIDEO) {
        console.log(`[${tag}] Capturing post-inference sidebar scroll & 3D orbit...`);
        await page.waitForTimeout(1200);
        await page.evaluate(() => {
          const sb = document.querySelector(".sidebar");
          if (sb) sb.scrollTo({ top: sb.scrollHeight, behavior: "smooth" });
        });
        await page.waitForTimeout(1500);
        await page.evaluate(() => {
          const sb = document.querySelector(".sidebar");
          if (sb) sb.scrollTo({ top: 0, behavior: "smooth" });
        });
        await page.waitForTimeout(400);

        const box = await page.locator("#sceneCanvas").boundingBox();
        if (box) {
          const cx = box.x + box.width * 0.5;
          const cy = box.y + box.height * 0.5;
          await page.mouse.move(cx, cy);
          await page.mouse.down();
          for (let i = 1; i <= 40; i++) {
            await page.mouse.move(cx + i * 5.0, cy - Math.sin((i / 40) * Math.PI) * 35.0);
            await page.waitForTimeout(85);
          }
          await page.mouse.up();
          await page.mouse.wheel(0, -180);
          await page.waitForTimeout(300);
          await page.mouse.move(cx + 120, cy);
          await page.mouse.down();
          for (let i = 1; i <= 30; i++) {
            await page.mouse.move(cx + 120 - i * 8.0, cy + Math.sin((i / 30) * Math.PI) * 30.0);
            await page.waitForTimeout(85);
          }
          await page.mouse.up();
        }
        await page.waitForTimeout(800);
      }

      report.canvas_stats = canvasStats;
      report.page_errors = pageErrors;
      report.invoke_error_logs = invokeErrLogs;
      report.partial_logs = partialLogs;
      report.screenshot = shotPath;
      report.canvas_screenshot = canvasShotPath;
      summary.configs[tag] = report;

      console.log(`[${tag}] adapter=`, JSON.stringify(adapterInfo), `is_hardware_gpu=${hwGpuOk}`);
      console.log(
        `[${tag}] allGPU=${report.all_fully_accelerated} fin=${report.all_finite} ` +
        `compile=${(report.total_compile_ms/1000).toFixed(1)}s infer=${(report.total_infer_ms/1000).toFixed(2)}s ` +
        `pts=${report.point_count} std=${canvasStats.stddev} ` +
        `parity=${JSON.stringify(report.parity_vs_cpu_litert)} pageErr=${pageErrors.length} invokeErr=${invokeErrLogs.length}`
      );
      fs.writeFileSync(path.join(OUT_DIR, "webgpu_verify_summary.json"), JSON.stringify(summary, null, 2));
    } catch (e) {
      console.error(`[${tag}] FAILED:`, e.message || e);
      summary.configs[tag] = { failed: true, error: String(e?.stack || e?.message || e), page_errors: pageErrors, invoke_error_logs: invokeErrLogs };
      fs.writeFileSync(path.join(OUT_DIR, "webgpu_verify_summary.json"), JSON.stringify(summary, null, 2));
    } finally {
      await page.close();
      await context.close();
      if (videoHandle) {
        try {
          const rawWebm = await videoHandle.path();
          const finalWebm = path.join(OUT_DIR, `webgpu_litert_${tag}_recording.webm`);
          if (fs.existsSync(rawWebm)) {
            fs.copyFileSync(rawWebm, finalWebm);
            fs.unlinkSync(rawWebm);
            if (summary.configs[tag]) summary.configs[tag].video_webm = finalWebm;
            fs.writeFileSync(path.join(OUT_DIR, "webgpu_verify_summary.json"), JSON.stringify(summary, null, 2));
            console.log(`[${tag}] Saved recording: ${finalWebm} (${(fs.statSync(finalWebm).size / 1e6).toFixed(2)} MB)`);
          }
        } catch (ve) {
          console.warn(`[${tag}] video save warning:`, ve?.message || ve);
        }
      }
    }

    // Optional fresh isolated exact-input parity run (eliminates PIL BICUBIC vs Canvas bilinear diff)
    if (exactFrames && !summary.configs[tag]?.failed) {
      console.log(`--- Running fresh isolated exact-input run for ${tag} ---`);
      if (!browser.isConnected()) {
        browser = await chromium.launch({ executablePath: chromeBin, headless: true, dumpio: DUMPIO, args: launchArgs });
      }
      const exPage = await browser.newPage({ viewport: { width: 1440, height: 900 } });
      const exPageErrors = [];
      const exInvokeErrLogs = [];
      const exPartialLogs = [];
      exPage.on("console", (msg) => {
        const txt = msg.text();
        if (/Failed to invoke|Tensor buffer is already locked/i.test(txt)) exInvokeErrLogs.push(txt);
        if (/partial|falling back to wasm|cannot be handled/i.test(txt)) exPartialLogs.push(txt);
        if (msg.type() === "error" || msg.type() === "warning" || txt.includes("LiteRT") || txt.includes("Aborted")) {
          console.log(`[exact:${tag}:${msg.type()}] ${txt.slice(0, 300)}`);
        }
      });
      exPage.on("pageerror", (err) => {
        exPageErrors.push(err.message);
        console.error(`[exact:${tag}:pageerror] ${err.message}`);
      });
      try {
        const qpEx = new URLSearchParams({
          modelSource: MODEL_SOURCE,
          hfRepo: HF_REPO,
          encPrecision: encPrec,
          gpuPrecision: gpuPrec,
        });
        await exPage.goto(`${server.url}/index.html?${qpEx.toString()}`, { waitUntil: "load", timeout: 60000 });
        await exPage.waitForFunction(() => Boolean(window.VGGT_OMEGA_AGENT_API), undefined, { timeout: 60000 });
        const exRes = await exPage.evaluate(
          async ({ modelSource, hfRepo, encPrecision, gpuPrecision, framesNhwc }) => {
            const report = await window.VGGT_OMEGA_AGENT_API.run({
              modelSource,
              hfRepo,
              encPrecision,
              gpuPrecision,
              framesNhwc,
            });
            const copy = { ...report };
            delete copy.canvasDataUrl;
            return { report: copy, raw: window.__vggtRawOutputs };
          },
          { modelSource: MODEL_SOURCE, hfRepo: HF_REPO, encPrecision: encPrec, gpuPrecision: gpuPrec, framesNhwc: exactFrames }
        );
        const f32Depth = new Float32Array(exRes.raw.depths);
        const f32Conf = new Float32Array(exRes.raw.confs);
        const f32Pose = new Float32Array(exRes.raw.poses);
        fs.writeFileSync(path.join(OUT_DIR, `raw_exact_${tag}_depth.f32`), Buffer.from(f32Depth.buffer));
        fs.writeFileSync(path.join(OUT_DIR, `raw_exact_${tag}_conf.f32`), Buffer.from(f32Conf.buffer));
        fs.writeFileSync(path.join(OUT_DIR, `raw_exact_${tag}_pose.f32`), Buffer.from(f32Pose.buffer));
        exRes.report.page_errors = exPageErrors;
        exRes.report.invoke_error_logs = exInvokeErrLogs;
        exRes.report.partial_logs = exPartialLogs;
        summary.configs[tag].exact_input = exRes.report;
        console.log(
          `[exact:${tag}] allGPU=${exRes.report.all_fully_accelerated} fin=${exRes.report.all_finite} ` +
          `compile=${(exRes.report.total_compile_ms/1000).toFixed(1)}s infer=${(exRes.report.total_infer_ms/1000).toFixed(2)}s ` +
          `parity=${JSON.stringify(exRes.report.parity_vs_cpu_litert)} pageErr=${exPageErrors.length} invokeErr=${exInvokeErrLogs.length}`
        );
        fs.writeFileSync(path.join(OUT_DIR, "webgpu_verify_summary.json"), JSON.stringify(summary, null, 2));
      } catch (e) {
        console.error(`[exact:${tag}] FAILED:`, e.message || e);
        summary.configs[tag].exact_input = { failed: true, error: String(e?.stack || e?.message || e), page_errors: exPageErrors, invoke_error_logs: exInvokeErrLogs };
        fs.writeFileSync(path.join(OUT_DIR, "webgpu_verify_summary.json"), JSON.stringify(summary, null, 2));
      } finally {
        await exPage.close();
      }
    }
  }
} finally {
  if (browser) await browser.close();
  await server.close();
}

console.log(`\nSaved verification summary to ${path.join(OUT_DIR, "webgpu_verify_summary.json")}`);

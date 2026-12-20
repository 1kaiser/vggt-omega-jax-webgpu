#!/usr/bin/env node
/**
 * Zero-dependency ESM HTTP server for VGGT-Omega LiteRT WebGPU.
 * Sets COOP/COEP headers for WASM/WebGPU compatibility and maps
 * /models/litert/r256_s4/* to a local shard directory when provided.
 */

import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".wasm": "application/wasm",
  ".tflite": "application/octet-stream",
  ".md": "text/markdown; charset=utf-8",
  ".ply": "application/octet-stream",
  ".glb": "model/gltf-binary",
};

function safeJoin(rootDir, relPath) {
  const normalized = path.normalize(relPath).replace(/^(\.\.(\/|\\|$))+/, "");
  const full = path.resolve(rootDir, normalized);
  if (!full.startsWith(path.resolve(rootDir))) return null;
  return full;
}

export async function startWebGpuServer({
  port = 0,
  host = "127.0.0.1",
  webDir = __dirname,
  repoRoot = path.resolve(__dirname, ".."),
  modelsDir = null,
} = {}) {
  const resolvedModels = modelsDir ? path.resolve(modelsDir) : null;

  const server = http.createServer((req, res) => {
    const rawUrl = (req.url || "/").split("?")[0];
    const urlPath = decodeURIComponent(rawUrl);

    // Cross-origin isolation & CORS headers for LiteRT.js + WebGPU
    res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
    res.setHeader("Cross-Origin-Embedder-Policy", "credentialless");
    res.setHeader("Cross-Origin-Resource-Policy", "cross-origin");
    res.setHeader("Access-Control-Allow-Origin", "*");
    res.setHeader("Cache-Control", "no-store");

    let filePath = null;
    if (urlPath.startsWith("/models/litert/r256_s4/")) {
      const sub = urlPath.slice("/models/litert/r256_s4/".length);
      if (resolvedModels) {
        filePath = safeJoin(resolvedModels, sub);
      }
      if (!filePath || !fs.existsSync(filePath)) {
        filePath = safeJoin(path.join(webDir, "models/litert/r256_s4"), sub);
      }
    } else if (urlPath.startsWith("/skills/")) {
      filePath = safeJoin(repoRoot, urlPath.slice(1));
    } else {
      const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
      filePath = safeJoin(webDir, rel);
    }

    if (!filePath || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      console.warn(`[404] ${urlPath}`);
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
      res.end(`Not found: ${urlPath}`);
      return;
    }

    const stat = fs.statSync(filePath);
    const ext = path.extname(filePath).toLowerCase();
    res.writeHead(200, {
      "Content-Type": MIME_TYPES[ext] || "application/octet-stream",
      "Content-Length": stat.size,
    });
    if (req.method === "HEAD") {
      res.end();
      return;
    }
    fs.createReadStream(filePath).pipe(res);
  });

  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, host, resolve);
  });
  const addr = server.address();
  const url = `http://${host}:${addr.port}`;
  return {
    server,
    port: addr.port,
    url,
    close: () => new Promise((resolve) => server.close(resolve)),
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const args = process.argv.slice(2);
  const getArg = (flag, dflt) => {
    const idx = args.indexOf(flag);
    return idx >= 0 && args[idx + 1] ? args[idx + 1] : dflt;
  };
  const port = Number(getArg("--port", "8877"));
  const host = getArg("--host", "127.0.0.1");
  const modelsDir = getArg("--models-dir", process.env.VGGT_LITERT_MODELS_DIR || null);
  const srv = await startWebGpuServer({ port, host, modelsDir });
  console.log(`VGGT-Omega LiteRT WebGPU server listening at ${srv.url}`);
  if (modelsDir) console.log(`Serving /models/litert/r256_s4/* from ${path.resolve(modelsDir)}`);
}

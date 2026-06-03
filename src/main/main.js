const { app, BrowserWindow, clipboard, dialog, ipcMain, shell } = require("electron");
const fs = require("node:fs");
const http = require("node:http");
const os = require("node:os");
const path = require("node:path");
const { execFile, spawn } = require("node:child_process");

const ROOT = path.resolve(__dirname, "../..");
const BACKEND_PATH = path.join(ROOT, "backend");
const PYTHON = process.env.COSMOS_PYTHON || path.join(ROOT, ".venv/bin/python");
const DEFAULT_MODEL_PATH = "models/cosmos3-super-q8";
const DEFAULT_MODEL_ID = "nvidia/Cosmos3-Super-Text2Image";
const DEFAULT_NEGATIVE_PROMPT =
  "waxy skin, plastic skin, over-smoothed face, blurry fine details, smeared small details, distorted small accessories, malformed anatomy, misspelled lettering, illegible lettering, random text, watermark, signature";
const BACKEND_MEMORY_VISIBLE_MS = 10 * 60 * 1000;

let apiServer = null;
let apiPort = 7860;
let apiBusy = false;
let activeBackendJobs = 0;
let latestBackendMemoryBytes = 0;
let peakBackendMemoryBytes = 0;
let backendMemoryUpdatedAt = 0;

function beginBackendJob() {
  if (activeBackendJobs === 0) {
    latestBackendMemoryBytes = 0;
    peakBackendMemoryBytes = 0;
  }
  activeBackendJobs += 1;
  backendMemoryUpdatedAt = Date.now();
}

function finishBackendJob() {
  activeBackendJobs = Math.max(0, activeBackendJobs - 1);
  backendMemoryUpdatedAt = Date.now();
}

function createWindow() {
  const win = new BrowserWindow({
    width: 1280,
    height: 820,
    minWidth: 900,
    minHeight: 640,
    title: "Cosmos3 MLX Text-to-Image",
    backgroundColor: "#101216",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false
    }
  });

  win.loadFile(path.join(ROOT, "src/renderer/index.html"));
}

function fsPython() {
  if (fs.existsSync(PYTHON)) return PYTHON;
  return process.env.COSMOS_PYTHON || "python3";
}

function pythonCommand(args, options = {}) {
  const env = {
    ...process.env,
    PYTHONPATH: BACKEND_PATH
  };
  const command = options.python || fsPython();
  return spawn(command, ["-m", "cosmos_mlx", ...args], {
    cwd: ROOT,
    env
  });
}

function parseJsonLines(buffer, onJson, onText) {
  const lines = buffer.split(/\r?\n/);
  const rest = lines.pop() || "";
  for (const line of lines) {
    if (!line.trim()) continue;
    try {
      onJson(JSON.parse(line));
    } catch {
      onText(line);
    }
  }
  return rest;
}

function classifyBackendStderr(line) {
  if (line.includes("[transformers] PyTorch was not found")) {
    return "info";
  }
  return "error";
}

function normalizeBackendMessage(message) {
  if (message && message.type === "image" && message.path && !path.isAbsolute(message.path)) {
    return { ...message, path: path.resolve(ROOT, message.path) };
  }
  return message;
}

function updateBackendMemory(message) {
  const memory = message && message.memory;
  if (!memory) return;
  const current = Number(memory.used_bytes || 0);
  const peak = Number(memory.peak_used_bytes || memory.peak_bytes || 0);
  if (Number.isFinite(current) && current > 0) latestBackendMemoryBytes = current;
  if (Number.isFinite(current) && current > 0) peakBackendMemoryBytes = Math.max(peakBackendMemoryBytes, current);
  if (Number.isFinite(peak) && peak > 0) peakBackendMemoryBytes = Math.max(peakBackendMemoryBytes, peak);
  backendMemoryUpdatedAt = Date.now();
}

function runBackendJob(event, channel, args) {
  const child = pythonCommand(args);
  beginBackendJob();
  let stdoutRest = "";
  let stderr = "";

  child.stdout.setEncoding("utf8");
  child.stderr.setEncoding("utf8");

  child.stdout.on("data", (chunk) => {
    stdoutRest = parseJsonLines(
      stdoutRest + chunk,
      (message) => {
        const normalized = normalizeBackendMessage(message);
        updateBackendMemory(normalized);
        event.sender.send(channel, normalized);
      },
      (line) => event.sender.send(channel, { type: "log", level: "info", message: line })
    );
  });

  child.stderr.on("data", (chunk) => {
    stderr += chunk;
    for (const line of chunk.split(/\r?\n/).filter(Boolean)) {
      event.sender.send(channel, { type: "log", level: classifyBackendStderr(line), message: line });
    }
  });

  child.on("close", (code) => {
    if (stdoutRest.trim()) {
      try {
        const normalized = normalizeBackendMessage(JSON.parse(stdoutRest));
        updateBackendMemory(normalized);
        event.sender.send(channel, normalized);
      } catch {
        event.sender.send(channel, { type: "log", level: "info", message: stdoutRest.trim() });
      }
    }
    finishBackendJob();
    event.sender.send(channel, {
      type: "done",
      ok: code === 0,
      code,
      stderr: stderr.trim()
    });
  });

  return child;
}

function modelState(modelPath = DEFAULT_MODEL_PATH) {
  const absolute = path.resolve(ROOT, modelPath);
  const manifest = path.join(absolute, "mlx_manifest.json");
  const vaeConfig = path.join(absolute, "vae", "config.json");
  return {
    modelPath,
    absolutePath: absolute,
    manifestExists: fs.existsSync(manifest),
    vaeExists: fs.existsSync(vaeConfig),
    ready: fs.existsSync(manifest) && fs.existsSync(vaeConfig)
  };
}

function listOutputImages(limit = 8) {
  const outputDir = path.join(ROOT, "outputs");
  if (!fs.existsSync(outputDir)) return [];
  const allowed = new Set([".png", ".jpg", ".jpeg", ".webp"]);
  return fs
    .readdirSync(outputDir)
    .filter((name) => !name.startsWith("._") && allowed.has(path.extname(name).toLowerCase()))
    .map((name) => {
      const filePath = path.join(outputDir, name);
      const stat = fs.statSync(filePath);
      return { path: filePath, name, mtimeMs: stat.mtimeMs };
    })
    .sort((a, b) => b.mtimeMs - a.mtimeMs)
    .slice(0, limit);
}

function bytesToGb(bytes) {
  return Math.round((bytes / 1024 ** 3) * 10) / 10;
}

function gcd(a, b) {
  let left = Math.abs(Number(a) || 0);
  let right = Math.abs(Number(b) || 0);
  while (right) {
    const next = left % right;
    left = right;
    right = next;
  }
  return left || 1;
}

function aspectRatio(width, height) {
  const divisor = gcd(width, height);
  return `${Math.round(width / divisor)},${Math.round(height / divisor)}`;
}

function isJsonPrompt(text) {
  const trimmed = String(text || "").trim();
  if (!trimmed || !["{", "["].includes(trimmed[0])) return false;
  try {
    JSON.parse(trimmed);
    return true;
  } catch {
    return false;
  }
}

function quotedTextElements(prompt) {
  return Array.from(String(prompt || "").matchAll(/"([^"]{1,120})"/g)).map((match) => ({
    text: match[1],
    requirements: "Render this text exactly as written, with clean spelling, centered alignment, crisp edges, and high legibility."
  }));
}

function buildStructuredPrompt(prompt, width, height) {
  const cleanPrompt = String(prompt || "").replace(/\s+/g, " ").trim();
  const textElements = quotedTextElements(cleanPrompt);
  const textInstruction =
    textElements.length > 0
      ? `Visible text must match the quoted wording exactly: ${textElements.map((item) => `"${item.text}"`).join(", ")}.`
      : "Do not add visible text, logos, watermarks, or signatures unless explicitly requested.";
  const caption = `${cleanPrompt} High-end photorealistic editorial photography. Natural skin texture with visible pores and fine micro-contrast where people appear, realistic individual hair strands, crisp geometry for small accessories, sharp fabric weave, coherent glass and window reflections, physically plausible lighting, and sharp focus on the subject-defining details. ${textInstruction} Avoid waxy skin, plastic smoothing, smeared small accessories, malformed small details, soft low-frequency texture, and generic AI gloss.`;
  return JSON.stringify({
    subjects: [
      {
        description: cleanPrompt,
        appearance_details:
          "Preserve all explicitly named clothing, accessories, materials, colors, facial details, and scene objects from the prompt. Render small accessories with clean edges and stable geometry.",
        relationship: "Primary subject and requested scene described by the user prompt",
        location: "Main focal area of the frame",
        relative_size: "Large enough for the requested fine details to be readable at the chosen resolution",
        orientation: "Natural camera-facing composition unless the prompt states otherwise",
        pose: "Natural, coherent pose matching the prompt",
        clothing: "Only the clothing explicitly requested in the prompt",
        expression: "Natural expression matching the prompt mood",
        gender: "As specified by the prompt",
        age: "As specified by the prompt",
        skin_tone_and_texture:
          "Natural skin tone and realistic skin texture with pores and subtle imperfections when a person is present",
        facial_features: "Coherent facial structure, realistic eyes, lips, nose, hairline, and natural asymmetry",
        number_of_subjects: 1
      }
    ],
    subject_details: {
      user_request: cleanPrompt,
      fine_detail_priority:
        "Prioritize face, hair, small accessories, fabric texture, hands, jewelry, and any explicitly requested typography.",
      typography: textInstruction,
      material_detail:
        "Avoid painterly blur and over-smoothed surfaces; preserve believable local texture and edge definition."
    },
    background_setting:
      "Detailed environment exactly matching the prompt, with coherent depth, perspective, reflections, and spatial relationships.",
    lighting: {
      conditions: "Physically plausible cinematic lighting matching the prompt",
      direction: "Motivated by visible scene light sources",
      shadows: "Soft but coherent contact shadows and realistic occlusion",
      illumination_effect: "Preserve dimensionality, skin detail, fabric weave, and readable small forms without plastic smoothing"
    },
    aesthetics: {
      composition: "Refined editorial composition with the primary subject clearly readable",
      color_scheme: "Natural color separation with balanced contrast",
      mood_atmosphere: "Premium photorealistic image matching the prompt",
      patterns: "Use prompt-specified fabric, object, and environmental patterns only"
    },
    cinematography: {
      framing: "Subject-forward medium or medium-close composition unless the prompt asks otherwise",
      camera_angle: "Natural eye-level or slightly cinematic angle",
      depth_of_field: "Controlled depth of field; subject-defining details remain sharp",
      focus: "Sharp focus on the main subject, accessories, fabric, and requested text",
      lens_focal_length: "50mm editorial photography look unless the prompt asks otherwise"
    },
    style_medium: "Photography",
    artistic_style: "Photorealistic high-end editorial photography",
    context: "Text-to-image generation from the user prompt",
    text_and_signage_elements: textElements,
    quadrant_scan: {
      top_left: "Scene content continues coherently with no random text or artifacts",
      top_right: "Scene content continues coherently with no random text or artifacts",
      bottom_left: "Scene content continues coherently with no random text or artifacts",
      bottom_right: "Scene content continues coherently with no random text or artifacts",
      absolute_center: "Primary subject and requested details remain the visual anchor"
    },
    comprehensive_t2i_caption: caption,
    visual_quality_targets:
      "Photorealistic, crisp fine detail, natural skin texture, precise small accessories, legible explicit typography, realistic fabric and reflections.",
    resolution: {
      H: height,
      W: width
    },
    aspect_ratio: aspectRatio(width, height)
  });
}

function promptForBackend(prompt, width, height, structuredPrompt = true) {
  if (!structuredPrompt || isJsonPrompt(prompt)) return prompt;
  return buildStructuredPrompt(prompt, width, height);
}

function sumProcessTreeRss(rootPid, psOutput) {
  const byParent = new Map();
  const rssByPid = new Map();
  for (const line of psOutput.split(/\r?\n/)) {
    const match = line.match(/^\s*(\d+)\s+(\d+)\s+(\d+)\s+(.+)$/);
    if (!match) continue;
    const pid = Number(match[1]);
    const ppid = Number(match[2]);
    const rssBytes = Number(match[3]) * 1024;
    if (!Number.isFinite(pid) || !Number.isFinite(ppid) || !Number.isFinite(rssBytes)) continue;
    rssByPid.set(pid, rssBytes);
    if (!byParent.has(ppid)) byParent.set(ppid, []);
    byParent.get(ppid).push(pid);
  }

  let total = 0;
  const stack = [rootPid];
  const seen = new Set();
  while (stack.length > 0) {
    const pid = stack.pop();
    if (seen.has(pid)) continue;
    seen.add(pid);
    total += rssByPid.get(pid) || 0;
    for (const childPid of byParent.get(pid) || []) stack.push(childPid);
  }
  return total;
}

function appMemory() {
  const totalBytes = os.totalmem();
  return new Promise((resolve) => {
    execFile("ps", ["-axo", "pid=,ppid=,rss=,comm="], { maxBuffer: 1024 * 1024 }, (error, stdout) => {
      const fallbackBytes = process.memoryUsage().rss;
      const processTreeBytes = error ? fallbackBytes : Math.max(fallbackBytes, sumProcessTreeRss(process.pid, stdout));
      const backendAgeMs = backendMemoryUpdatedAt > 0 ? Date.now() - backendMemoryUpdatedAt : Infinity;
      const hasFreshBackendObservation = backendAgeMs <= BACKEND_MEMORY_VISIBLE_MS;
      const backendObservedBytes = hasFreshBackendObservation ? Math.max(latestBackendMemoryBytes, peakBackendMemoryBytes) : 0;
      const backendBytes = activeBackendJobs > 0 ? Math.max(latestBackendMemoryBytes, peakBackendMemoryBytes) : backendObservedBytes;
      const usedBytes = Math.max(processTreeBytes, backendBytes);
      const scope =
        backendBytes > processTreeBytes
          ? activeBackendJobs > 0
            ? "mlx-metal-observed-active"
            : "mlx-metal-observed-recent-peak"
          : error
            ? "electron-main-process"
            : "app-process-tree";
      resolve({
        scope,
        total_bytes: totalBytes,
        used_bytes: usedBytes,
        process_tree_bytes: processTreeBytes,
        backend_memory_bytes: backendBytes,
        backend_latest_memory_bytes: latestBackendMemoryBytes,
        backend_peak_memory_bytes: peakBackendMemoryBytes,
        backend_memory_age_ms: Number.isFinite(backendAgeMs) ? backendAgeMs : null,
        backend_memory_observation_seconds: Number.isFinite(backendAgeMs) ? Math.round(backendAgeMs / 1000) : null,
        backend_memory_visible_seconds: Math.round(BACKEND_MEMORY_VISIBLE_MS / 1000),
        backend_memory_fresh: hasFreshBackendObservation,
        active_backend_jobs: activeBackendJobs,
        total_gb: bytesToGb(totalBytes),
        used_gb: bytesToGb(usedBytes),
        process_tree_gb: bytesToGb(processTreeBytes),
        backend_observed_gb: bytesToGb(backendBytes),
        backend_latest_gb: bytesToGb(latestBackendMemoryBytes),
        backend_peak_gb: bytesToGb(peakBackendMemoryBytes),
        used_fraction: totalBytes > 0 ? usedBytes / totalBytes : 0
      });
    });
  });
}

function resolveOutputImage(imagePath) {
  const outputDir = path.join(ROOT, "outputs");
  const absolute = path.resolve(ROOT, imagePath || "");
  const relative = path.relative(outputDir, absolute);
  if (relative.startsWith("..") || path.isAbsolute(relative)) {
    throw new Error("Only files in outputs can be deleted from the UI.");
  }
  return absolute;
}

function generationArgs(payload) {
  const args = [
    "generate",
    "--model-path",
    payload.modelPath || DEFAULT_MODEL_PATH,
    "--prompt",
    payload.prompt,
    "--output",
    payload.outputPath,
    "--height",
    String(payload.height || 1024),
    "--width",
    String(payload.width || 1024),
    "--steps",
    String(payload.steps || 60),
    "--guidance",
    String(payload.guidance || 4),
    "--seed",
    String(payload.seed || 1143)
  ];
  if (payload.negativePrompt) args.push("--negative-prompt", payload.negativePrompt);
  if (payload.enableMlxGeneration || payload.enableExperimentalMlx) args.push("--enable-mlx-generation");
  if (payload.cacheQweights === false) {
    args.push("--no-cache-qweights");
  } else {
    args.push("--cache-qweights");
  }
  if (payload.layerCount !== null && payload.layerCount !== undefined && payload.layerCount !== "") {
    args.push("--layer-count", String(payload.layerCount));
  }
  return args;
}

function runGenerationForApi(payload) {
  return new Promise((resolve, reject) => {
    const child = pythonCommand(generationArgs(payload));
    beginBackendJob();
    let stdoutRest = "";
    let imagePath = null;
    const logs = [];
    let stderr = "";

    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk) => {
      stdoutRest = parseJsonLines(
        stdoutRest + chunk,
        (message) => {
          const normalized = normalizeBackendMessage(message);
          updateBackendMemory(normalized);
          logs.push(normalized);
          if (normalized.type === "image") imagePath = normalized.path;
        },
        (line) => logs.push({ type: "log", level: "info", message: line })
      );
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk;
      for (const line of chunk.split(/\r?\n/).filter(Boolean)) {
        logs.push({ type: "log", level: classifyBackendStderr(line), message: line });
      }
    });
    child.on("close", (code) => {
      if (stdoutRest.trim()) {
        try {
          const message = normalizeBackendMessage(JSON.parse(stdoutRest));
          updateBackendMemory(message);
          logs.push(message);
          if (message.type === "image") imagePath = message.path;
        } catch {
          logs.push({ type: "log", level: "info", message: stdoutRest.trim() });
        }
      }
      finishBackendJob();
      if (code !== 0 || !imagePath) {
        reject(new Error(stderr || `Generation failed with code ${code}.`));
        return;
      }
      resolve({ imagePath, logs });
    });
    child.on("error", (error) => {
      finishBackendJob();
      reject(error);
    });
  });
}

function parseApiBody(req) {
  return new Promise((resolve, reject) => {
    let body = "";
    req.on("data", (chunk) => {
      body += chunk;
      if (body.length > 2 * 1024 * 1024) {
        reject(new Error("Request body too large."));
        req.destroy();
      }
    });
    req.on("end", () => {
      try {
        resolve(body ? JSON.parse(body) : {});
      } catch {
        reject(new Error("Invalid JSON body."));
      }
    });
    req.on("error", reject);
  });
}

function writeJson(res, status, payload) {
  const data = JSON.stringify(payload);
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "access-control-allow-origin": "*",
    "access-control-allow-methods": "GET,POST,OPTIONS",
    "access-control-allow-headers": "content-type",
    "content-length": Buffer.byteLength(data)
  });
  res.end(data);
}

function normalizeApiGeneration(body) {
  const size = typeof body.size === "string" ? body.size.match(/^(\d+)x(\d+)$/) : null;
  const width = Number(body.width || (size ? size[1] : 1024));
  const height = Number(body.height || (size ? size[2] : 1024));
  const created = Date.now();
  if (!body.prompt || typeof body.prompt !== "string") {
    throw new Error("prompt is required.");
  }
  const structuredPrompt = body.structured_prompt ?? body.structuredPrompt ?? true;
  return {
    modelPath: body.model_path || body.modelPath || DEFAULT_MODEL_PATH,
    prompt: promptForBackend(body.prompt, width, height, structuredPrompt !== false),
    rawPrompt: body.prompt,
    structuredPrompt: structuredPrompt !== false && !isJsonPrompt(body.prompt),
    negativePrompt: body.negative_prompt || body.negativePrompt || DEFAULT_NEGATIVE_PROMPT,
    outputPath: path.join(ROOT, "outputs", `api-${created}.png`),
    width,
    height,
    steps: Number(body.steps || body.num_inference_steps || 60),
    guidance: Number(body.guidance || body.guidance_scale || 4),
    seed: Number(body.seed || 1143),
    enableMlxGeneration:
      body.enable_mlx_generation === true ||
      body.enableMlxGeneration === true ||
      body.enable_experimental_mlx === true ||
      body.enableExperimentalMlx === true,
    cacheQweights: body.cache_qweights !== false && body.cacheQweights !== false,
    layerCount: body.layer_count ?? body.layerCount ?? null,
    responseFormat: body.response_format || "path"
  };
}

function createApiServer(port) {
  return http.createServer(async (req, res) => {
    res.setHeader("access-control-allow-origin", "*");
    if (req.method === "OPTIONS") {
      writeJson(res, 204, {});
      return;
    }
    try {
      if (req.method === "GET" && (req.url === "/health" || req.url === "/")) {
        writeJson(res, 200, { ok: true, model: modelState(), busy: apiBusy });
        return;
      }
      if (req.method === "GET" && req.url === "/v1/models") {
        writeJson(res, 200, {
          object: "list",
          data: [{ id: DEFAULT_MODEL_PATH, object: "model", owned_by: "local" }]
        });
        return;
      }
      if (req.method === "POST" && (req.url === "/v1/images/generations" || req.url === "/generate")) {
        if (apiBusy) {
          writeJson(res, 409, { error: { message: "Cosmos3 API server is busy with another generation." } });
          return;
        }
        const requestBody = await parseApiBody(req);
        const payload = normalizeApiGeneration(requestBody);
        apiBusy = true;
        try {
          const result = await runGenerationForApi(payload);
          const data = { path: result.imagePath, url: `file://${result.imagePath}` };
          if (payload.responseFormat === "b64_json") {
            data.b64_json = fs.readFileSync(result.imagePath).toString("base64");
            delete data.url;
          }
          writeJson(res, 200, {
            id: `cosmos3-${Date.now()}`,
            object: "image.generation",
            created: Math.floor(Date.now() / 1000),
            model: payload.modelPath,
            data: [data]
          });
        } finally {
          apiBusy = false;
        }
        return;
      }
      writeJson(res, 404, { error: { message: "Not found." } });
    } catch (error) {
      writeJson(res, 400, { error: { message: error.message || String(error) } });
    }
  }).listen(port, "127.0.0.1");
}

function apiStatus() {
  return {
    running: Boolean(apiServer),
    port: apiPort,
    url: apiServer ? `http://127.0.0.1:${apiPort}` : null,
    busy: apiBusy
  };
}

async function startApiServer(port) {
  if (apiServer) return apiStatus();
  apiPort = Number(port || 7860);
  await new Promise((resolve, reject) => {
    apiServer = createApiServer(apiPort);
    apiServer.once("listening", resolve);
    apiServer.once("error", (error) => {
      apiServer = null;
      reject(error);
    });
  });
  return apiStatus();
}

ipcMain.handle("backend:status", async () => {
  return new Promise((resolve) => {
    const child = pythonCommand(["status", "--json"]);
    let out = "";
    let err = "";
    child.stdout.on("data", (chunk) => {
      out += chunk;
    });
    child.stderr.on("data", (chunk) => {
      err += chunk;
    });
    child.on("close", (code) => {
      try {
        resolve(JSON.parse(out));
      } catch {
        resolve({
          ok: false,
          code,
          error: err || out || "Could not parse backend status."
        });
      }
    });
    child.on("error", (error) => {
      resolve({
        ok: false,
        error: error.message,
        python: fsPython()
      });
    });
  });
});

ipcMain.handle("backend:modelState", async (_event, payload = {}) => {
  return modelState(payload.modelPath || DEFAULT_MODEL_PATH);
});

ipcMain.handle("backend:listOutputs", async (_event, payload = {}) => {
  return listOutputImages(payload.limit || 8);
});

ipcMain.handle("system:memory", async () => appMemory());

ipcMain.handle("file:showInFolder", async (_event, payload = {}) => {
  if (!payload.path) return { ok: false, error: "path is required." };
  shell.showItemInFolder(path.resolve(ROOT, payload.path));
  return { ok: true };
});

ipcMain.handle("file:showOutputs", async () => {
  const outputDir = path.join(ROOT, "outputs");
  if (!fs.existsSync(outputDir)) fs.mkdirSync(outputDir, { recursive: true });
  shell.openPath(outputDir);
  return { ok: true, path: outputDir };
});

ipcMain.handle("file:deleteImage", async (_event, payload = {}) => {
  if (!payload.path) return { ok: false, error: "path is required." };
  const absolute = resolveOutputImage(payload.path);
  if (!fs.existsSync(absolute)) return { ok: true, deleted: false, path: absolute };
  await shell.trashItem(absolute);
  return { ok: true, deleted: true, path: absolute };
});

ipcMain.handle("clipboard:writeText", async (_event, payload = {}) => {
  clipboard.writeText(String(payload.text || ""));
  return { ok: true };
});

ipcMain.handle("backend:inspect", async (_event, payload) => {
  return new Promise((resolve) => {
    const child = pythonCommand(["inspect", "--model-path", payload.modelPath || DEFAULT_MODEL_PATH]);
    let out = "";
    let err = "";
    child.stdout.on("data", (chunk) => {
      out += chunk;
    });
    child.stderr.on("data", (chunk) => {
      err += chunk;
    });
    child.on("close", (code) => {
      try {
        resolve(JSON.parse(out));
      } catch {
        resolve({ ok: false, code, error: err || out || "Could not inspect model." });
      }
    });
    child.on("error", (error) => {
      resolve({ ok: false, error: error.message });
    });
  });
});

ipcMain.handle("api:status", async () => apiStatus());

ipcMain.handle("api:start", async (_event, payload = {}) => {
  return startApiServer(payload.port || 7860);
});

ipcMain.handle("api:stop", async () => {
  if (!apiServer) return apiStatus();
  await new Promise((resolve) => apiServer.close(resolve));
  apiServer = null;
  apiBusy = false;
  return apiStatus();
});

ipcMain.on("backend:convert", (event, payload = {}) => {
  const args = [
    "convert",
    "--model-id",
    payload.modelId || DEFAULT_MODEL_ID,
    "--output",
    payload.outputDir || DEFAULT_MODEL_PATH,
    "--bits",
    String(payload.bits || 8),
    "--group-size",
    String(payload.groupSize || 64),
    "--include-vae"
  ];
  if (payload.sourceDir) args.push("--source", payload.sourceDir);
  runBackendJob(event, "backend:convert:event", args);
});

ipcMain.on("backend:generate", (event, payload) => {
  runBackendJob(event, "backend:generate:event", generationArgs(payload));
});

ipcMain.handle("dialog:directory", async () => {
  const result = await dialog.showOpenDialog({
    properties: ["openDirectory", "createDirectory"]
  });
  return result.canceled ? null : result.filePaths[0];
});

ipcMain.handle("dialog:file", async () => {
  const result = await dialog.showSaveDialog({
    defaultPath: "cosmos3-output.png",
    filters: [{ name: "PNG image", extensions: ["png"] }]
  });
  return result.canceled ? null : result.filePath;
});

app.whenReady().then(async () => {
  createWindow();
  if (process.env.COSMOS_API_AUTOSTART === "1") {
    try {
      await startApiServer(process.env.COSMOS_API_PORT || 7860);
    } catch (error) {
      console.error(`Cosmos API autostart failed: ${error.message || String(error)}`);
    }
  }
});

app.on("window-all-closed", () => {
  if (apiServer) {
    apiServer.close();
    apiServer = null;
  }
  if (process.platform !== "darwin") app.quit();
});

app.on("activate", () => {
  if (BrowserWindow.getAllWindows().length === 0) createWindow();
});

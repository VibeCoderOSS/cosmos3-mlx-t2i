const { app, BrowserWindow, dialog, ipcMain } = require("electron");
const path = require("node:path");
const { spawn } = require("node:child_process");

const ROOT = path.resolve(__dirname, "../..");
const BACKEND_PATH = path.join(ROOT, "backend");
const PYTHON = process.env.COSMOS_PYTHON || path.join(ROOT, ".venv/bin/python");

function createWindow() {
  const win = new BrowserWindow({
    width: 1240,
    height: 840,
    minWidth: 980,
    minHeight: 680,
    title: "Cosmos3 MLX Text-to-Image",
    backgroundColor: "#0f1115",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false
    }
  });

  win.loadFile(path.join(ROOT, "src/renderer/index.html"));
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

function runBackendJob(event, channel, args) {
  const child = pythonCommand(args);
  let stdoutRest = "";
  let stderr = "";

  child.stdout.setEncoding("utf8");
  child.stderr.setEncoding("utf8");

  child.stdout.on("data", (chunk) => {
    stdoutRest = parseJsonLines(
      stdoutRest + chunk,
      (message) => event.sender.send(channel, message),
      (line) => event.sender.send(channel, { type: "log", level: "info", message: line })
    );
  });

  child.stderr.on("data", (chunk) => {
    stderr += chunk;
    event.sender.send(channel, { type: "log", level: "error", message: chunk.trim() });
  });

  child.on("close", (code) => {
    if (stdoutRest.trim()) {
      try {
        event.sender.send(channel, JSON.parse(stdoutRest));
      } catch {
        event.sender.send(channel, { type: "log", level: "info", message: stdoutRest.trim() });
      }
    }
    event.sender.send(channel, {
      type: "done",
      ok: code === 0,
      code,
      stderr: stderr.trim()
    });
  });

  return child;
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

ipcMain.handle("backend:inspect", async (_event, payload) => {
  return new Promise((resolve) => {
    const child = pythonCommand(["inspect", "--model-path", payload.modelPath || "models/cosmos3-super-q8"]);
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

function fsPython() {
  const fs = require("node:fs");
  if (fs.existsSync(PYTHON)) return PYTHON;
  return process.env.COSMOS_PYTHON || "python3";
}

ipcMain.on("backend:convert", (event, payload) => {
  const args = [
    "convert",
    "--model-id",
    payload.modelId,
    "--output",
    payload.outputDir,
    "--bits",
    String(payload.bits),
    "--group-size",
    String(payload.groupSize)
  ];
  if (payload.sourceDir) args.push("--source", payload.sourceDir);
  if (payload.includeVae) args.push("--include-vae");
  runBackendJob(event, "backend:convert:event", args);
});

ipcMain.on("backend:generate", (event, payload) => {
  const args = [
    "generate",
    "--model-path",
    payload.modelPath,
    "--prompt",
    payload.prompt,
    "--output",
    payload.outputPath,
    "--height",
    String(payload.height),
    "--width",
    String(payload.width),
    "--steps",
    String(payload.steps),
    "--guidance",
    String(payload.guidance),
    "--seed",
    String(payload.seed)
  ];
  if (payload.enableExperimentalMlx) args.push("--enable-experimental-mlx");
  if (payload.cacheQweights === false) {
    args.push("--no-cache-qweights");
  } else {
    args.push("--cache-qweights");
  }
  if (payload.layerCount !== null && payload.layerCount !== undefined && payload.layerCount !== "") {
    args.push("--layer-count", String(payload.layerCount));
  }
  runBackendJob(event, "backend:generate:event", args);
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

app.whenReady().then(createWindow);

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") app.quit();
});

app.on("activate", () => {
  if (BrowserWindow.getAllWindows().length === 0) createWindow();
});

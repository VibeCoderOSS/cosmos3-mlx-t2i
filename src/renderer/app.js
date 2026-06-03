const statusButton = document.getElementById("statusButton");
const statusStrip = document.getElementById("statusStrip");
const statusText = document.getElementById("statusText");
const logEl = document.getElementById("log");
const previewImage = document.getElementById("previewImage");
const previewStatus = document.getElementById("previewStatus");
const convertForm = document.getElementById("convertForm");
const generateForm = document.getElementById("generateForm");
const cosmosApi = window.cosmos || {
  status: async () => ({
    backend_ok: false,
    apple_silicon: false,
    dependencies: [],
    missing: [],
    ready_for_conversion: false,
    ready_for_generation: false,
    generation_note: "Electron preload API is not available in this static browser preview."
  }),
  inspect: async () => ({ error: "Electron preload API is not available in this static browser preview." }),
  chooseDirectory: async () => null,
  chooseOutputFile: async () => null,
  convert: () => {},
  generate: () => {},
  onConvertEvent: () => () => {},
  onGenerateEvent: () => () => {}
};

function field(id) {
  return document.getElementById(id);
}

function appendLog(message, level = "info") {
  const time = new Date().toLocaleTimeString();
  logEl.textContent += `[${time}] ${level.toUpperCase()} ${message}\n`;
  logEl.scrollTop = logEl.scrollHeight;
}

function setStatus(kind, message) {
  const dot = statusStrip.querySelector(".status-dot");
  dot.className = `status-dot ${kind}`;
  statusText.textContent = message;
}

function summarizeStatus(status) {
  const missing = (status.dependencies || []).filter((item) => !item.available).map((item) => item.name);
  const importFailures = status.import_failures || [];
  const conversionFailures = status.conversion_failures || [];
  if (!status.apple_silicon) {
    return { kind: "warn", message: "Backend reachable, but this machine is not detected as Apple Silicon." };
  }
  if (missing.length > 0) {
    return { kind: "warn", message: `Backend reachable. Missing: ${missing.join(", ")}` };
  }
  if (conversionFailures.length > 0) {
    return { kind: "warn", message: `Converter dependencies not ready: ${conversionFailures.map((item) => item.name).join(", ")}` };
  }
  if (status.ready_for_conversion && !status.ready_for_mlx_runtime) {
    const failures = importFailures.map((item) => item.name).join(", ");
    return {
      kind: "warn",
      message: failures
        ? `Q8 converter ready. Generation runtime not ready: ${failures}`
        : "Q8 converter ready. MLX Metal runtime is not accessible in this session."
    };
  }
  if (status.mlx_runtime && !status.mlx_runtime.ok) {
    return { kind: "warn", message: "MLX is installed, but Metal runtime is not accessible in this session." };
  }
  if (status.ready_for_conversion) {
    return { kind: "good", message: "Backend is ready for Q8 conversion on Apple Silicon." };
  }
  return { kind: "warn", message: "Backend reachable, but generation is not ready yet." };
}

async function checkStatus() {
  statusButton.disabled = true;
  appendLog("Checking backend status...");
  try {
    const status = await cosmosApi.status();
    appendLog(JSON.stringify(status, null, 2));
    const summary = summarizeStatus(status);
    setStatus(summary.kind, summary.message);
  } catch (error) {
    setStatus("bad", "Backend status failed.");
    appendLog(error.message || String(error), "error");
  } finally {
    statusButton.disabled = false;
  }
}

document.querySelectorAll("[data-pick]").forEach((button) => {
  button.addEventListener("click", async () => {
    const target = field(button.dataset.pick);
    const value = await cosmosApi.chooseDirectory();
    if (value) target.value = value;
  });
});

document.getElementById("pickOutput").addEventListener("click", async () => {
  const value = await cosmosApi.chooseOutputFile();
  if (value) field("outputPath").value = value;
});

document.getElementById("clearLog").addEventListener("click", () => {
  logEl.textContent = "";
});

statusButton.addEventListener("click", checkStatus);

document.getElementById("inspectModel").addEventListener("click", async () => {
  const modelPath = field("modelPath").value.trim() || "models/cosmos3-super-q8";
  appendLog(`Inspecting Q8 model at ${modelPath}`);
  const result = await cosmosApi.inspect({ modelPath });
  appendLog(JSON.stringify(result, null, 2), result.error ? "error" : "info");
});

cosmosApi.onConvertEvent((message) => {
  if (message.type === "progress") {
    appendLog(`${message.stage}: ${message.message}`);
  } else if (message.type === "done") {
    appendLog(`Conversion process exited with code ${message.code}.`, message.ok ? "info" : "error");
  } else {
    appendLog(message.message || JSON.stringify(message), message.level || "info");
  }
});

cosmosApi.onGenerateEvent((message) => {
  if (message.type === "image") {
    previewImage.src = `file://${message.path}?t=${Date.now()}`;
    previewStatus.textContent = message.path;
    appendLog(`Image saved: ${message.path}`);
  } else if (message.type === "done") {
    appendLog(`Generation process exited with code ${message.code}.`, message.ok ? "info" : "error");
  } else {
    appendLog(message.message || JSON.stringify(message), message.level || "info");
  }
});

convertForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const payload = {
    modelId: field("modelId").value.trim(),
    sourceDir: field("sourceDir").value.trim(),
    outputDir: field("outputDir").value.trim(),
    bits: 8,
    groupSize: Number(field("groupSize").value),
    includeVae: field("includeVae").checked
  };
  if (!payload.outputDir) {
    appendLog("Converted model folder is required.", "error");
    return;
  }
  appendLog(`Starting conversion to ${payload.outputDir}`);
  cosmosApi.convert(payload);
});

generateForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const payload = {
    modelPath: field("modelPath").value.trim(),
    prompt: field("prompt").value.trim(),
    outputPath: field("outputPath").value.trim(),
    width: Number(field("width").value),
    height: Number(field("height").value),
    steps: Number(field("steps").value),
    guidance: Number(field("guidance").value),
    seed: Number(field("seed").value),
    enableExperimentalMlx: field("enableExperimentalMlx").checked,
    cacheQweights: field("cacheQweights").checked,
    layerCount: field("layerCount").value.trim() === "" ? null : Number(field("layerCount").value)
  };
  if (!payload.modelPath || !payload.prompt || !payload.outputPath) {
    appendLog("Model folder, prompt, and output PNG are required.", "error");
    return;
  }
  appendLog("Starting image generation.");
  cosmosApi.generate(payload);
});

checkStatus();

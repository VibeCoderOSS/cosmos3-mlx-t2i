const fs = require("node:fs");
const path = require("node:path");

const root = path.resolve(__dirname, "..");
const required = [
  "package.json",
  "src/main/main.js",
  "src/main/preload.js",
  "src/renderer/index.html",
  "src/renderer/app.js",
  "src/renderer/styles.css",
  "backend/cosmos_mlx/cli.py",
  "backend/cosmos_mlx/env.py",
  "backend/cosmos_mlx/converter.py",
  "backend/cosmos_mlx/denoising.py",
  "backend/cosmos_mlx/inference.py",
  "backend/cosmos_mlx/quantization.py",
  "backend/cosmos_mlx/safetensor_reader.py",
  "backend/cosmos_mlx/q8_loader.py",
  "backend/cosmos_mlx/scheduler.py",
  "backend/cosmos_mlx/vae.py",
  "backend/cosmos_mlx/prompt.py",
  "backend/cosmos_mlx/latents.py",
  "backend/cosmos_mlx/layers.py"
];

let failed = false;
for (const file of required) {
  const fullPath = path.join(root, file);
  if (!fs.existsSync(fullPath)) {
    console.error(`missing ${file}`);
    failed = true;
  }
}

const rendererHtml = fs.readFileSync(path.join(root, "src/renderer/index.html"), "utf8");
const rendererApp = fs.readFileSync(path.join(root, "src/renderer/app.js"), "utf8");
const mainProcess = fs.readFileSync(path.join(root, "src/main/main.js"), "utf8");
const inference = fs.readFileSync(path.join(root, "backend/cosmos_mlx/inference.py"), "utf8");
const backendCli = fs.readFileSync(path.join(root, "backend/cosmos_mlx/cli.py"), "utf8");
const backendPrompt = fs.readFileSync(path.join(root, "backend/cosmos_mlx/prompt.py"), "utf8");

const sizePresets = [...rendererHtml.matchAll(/data-size="(\d+x\d+)"/g)].map((match) => match[1]);
if (!sizePresets.length || !sizePresets.every((size) => size.split("x").map(Number).every((value) => value >= 1024))) {
  console.error(`suggested size presets must stay at 1024x1024 or higher: ${sizePresets.join(", ")}`);
  failed = true;
}

const qualityChecks = [
  [rendererHtml.includes("Local AI is King") && rendererHtml.includes("T-shirt"), "default prompt should keep the T-shirt text sample"],
  [!rendererHtml.includes("red dress"), "default prompt should not mention a dress"],
  [rendererHtml.includes('id="useStructuredPrompt" type="checkbox" checked'), "structured prompt should default on"],
  [
    rendererHtml.includes('id="stepsRange" type="range" min="1" max="80" step="1" value="60"') &&
      rendererHtml.includes('id="steps" type="number" min="1" max="80" step="1" value="60"') &&
      rendererHtml.includes('"steps":60'),
    "UI should default visible generation steps to 60",
  ],
  [
    rendererApp.includes("comprehensive_t2i_caption") &&
      rendererApp.includes("subjects:") &&
      rendererApp.includes("quadrant_scan") &&
      rendererApp.includes("const shortSide = 1024"),
    "renderer should build expanded structured 1024+ prompts",
  ],
  [
    !rendererApp.includes("crisp crown geometry") && !rendererApp.includes("readable printed shirt lettering"),
    "structured prompt builder should not inject example-specific details into every prompt",
  ],
  [
    rendererHtml.includes("distorted small accessories") &&
      rendererApp.includes("distorted small accessories") &&
      mainProcess.includes("distorted small accessories") &&
      !rendererHtml.includes("malformed crown") &&
      !rendererHtml.includes("distorted jewelry") &&
      !rendererApp.includes("smeared jewelry") &&
      !mainProcess.includes("smeared jewelry"),
    "negative prompt and structured prompt should stay generic, not crown/jewelry-specific",
  ],
  [
    !rendererHtml.includes("Experimental MLX path") &&
      !rendererApp.includes("enableExperimentalMlx") &&
      backendCli.includes("--enable-mlx-generation") &&
      mainProcess.includes("--enable-mlx-generation"),
    "UI should expose the verified MLX path without an experimental runtime label",
  ],
  [
    mainProcess.includes("BACKEND_MEMORY_VISIBLE_MS") &&
      mainProcess.includes("mlx-metal-observed-recent-peak") &&
      mainProcess.includes("backend_memory_observation_seconds") &&
      rendererApp.includes("App-observed memory") &&
      rendererApp.includes("refreshMemory();"),
    "main process and renderer should keep observed MLX memory visible instead of dropping to system/process-only counters",
  ],
  [
    mainProcess.includes("function buildStructuredPrompt") &&
      mainProcess.includes("promptForBackend(body.prompt") &&
      mainProcess.includes("structured_prompt") &&
      mainProcess.includes("DEFAULT_NEGATIVE_PROMPT"),
    "API generation should use structured prompt and default negative prompt unless explicitly disabled",
  ],
  [
    inference.includes("height: int = 1024") &&
      inference.includes("width: int = 1024") &&
      backendCli.includes('--height", type=int, default=1024') &&
      backendCli.includes('--width", type=int, default=1024') &&
      backendPrompt.includes("height: int = 1024") &&
      backendPrompt.includes("width: int = 1024") &&
      mainProcess.includes("String(payload.height || 1024)") &&
      mainProcess.includes("String(payload.width || 1024)") &&
      mainProcess.includes("body.width || (size ? size[1] : 1024)") &&
      mainProcess.includes("body.height || (size ? size[2] : 1024)") &&
      mainProcess.includes("String(payload.steps || 60)") &&
      mainProcess.includes("body.steps || body.num_inference_steps || 60") &&
      backendCli.includes('--steps", type=int, default=60') &&
      inference.includes("steps: int = 60") &&
      rendererApp.includes('return Number(field("width").value) || 1024') &&
      rendererApp.includes('return Number(field("height").value) || 1024'),
    "generation defaults and fallbacks should stay at 1024x1024 and 60 steps",
  ],
  [
    inference.includes("released transformer and QWeight caches before Wan VAE decode") &&
      inference.indexOf("model.weights.close()") < inference.indexOf("vae.decode_mlx"),
    "inference should release transformer/QWeight caches before Wan VAE decode",
  ],
];
for (const [ok, message] of qualityChecks) {
  if (!ok) {
    console.error(message);
    failed = true;
  }
}

if (failed) {
  process.exit(1);
}

console.log("project files ok");

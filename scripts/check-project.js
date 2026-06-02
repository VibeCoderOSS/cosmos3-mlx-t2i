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

if (failed) {
  process.exit(1);
}

console.log("project files ok");

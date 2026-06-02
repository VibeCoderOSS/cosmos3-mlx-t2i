# Cosmos3 Super Q8 MLX Text-to-Image

Electron UI plus Python/MLX backend for running `nvidia/Cosmos3-Super-Text2Image` locally on Apple Silicon.

This repository intentionally does not include model weights. The setup script downloads the Hugging Face checkpoint into a local cache and converts the image-generation weights to Q8.

## Hardware

Recommended:

- Apple Silicon Mac with MLX Metal support.
- 128 GB unified memory or more for the Super model.
- At least 230 GB free disk space for the Hugging Face cache plus Q8 output.
- macOS with `python3`, `npm`, and command line build tools available.

## One-Line Setup

From the repository root:

```sh
bash scripts/setup_macos_q8.sh && npm run dev
```

That command installs Node/Python dependencies, downloads the Cosmos3 Super Text-to-Image checkpoint, converts Q8 weights into `models/cosmos3-super-q8`, validates the runtime, and starts the Electron UI.

If Hugging Face denies access, log in first:

```sh
.venv/bin/huggingface-cli login
```

Then rerun:

```sh
bash scripts/setup_macos_q8.sh && npm run dev
```

## What Gets Downloaded

The setup script uses:

```text
nvidia/Cosmos3-Super-Text2Image
```

Local generated paths:

- `models/hf-cache`: Hugging Face snapshot cache.
- `models/cosmos3-super-q8`: converted Q8 MLX model.
- `outputs/`: generated PNGs.

These paths are ignored by git.

## Run

After setup:

```sh
npm run dev
```

The UI defaults to a fast verified mode:

- Resolution: `1280 x 720`
- Steps: `4`
- Guidance: `1`
- Precision: Q8 only

Higher step counts or CFG guidance above 1 improve sampling options but are slower because guidance uses a second transformer pass.

## CLI

Generate from the command line:

```sh
PYTHONPATH=backend .venv/bin/python -m cosmos_mlx generate \
  --model-path models/cosmos3-super-q8 \
  --prompt "A clean robotics laboratory with a metallic robot arm." \
  --output outputs/cosmos3-output.png \
  --height 720 \
  --width 1280 \
  --steps 4 \
  --guidance 1 \
  --seed 123
```

Check environment:

```sh
PYTHONPATH=backend .venv/bin/python -m cosmos_mlx status
```

Inspect converted Q8 model:

```sh
PYTHONPATH=backend .venv/bin/python -m cosmos_mlx inspect --model-path models/cosmos3-super-q8
```

## Notes

- This is image-only Text-to-Image. Video and audio paths are intentionally out of scope.
- The converter exposes Q8 only. Other precision modes are not part of this package.
- MLX Metal access is required for final image generation.
- The fast 720p mode has been verified on an M4 Max with 128 GB unified memory. Higher quality settings need more time.

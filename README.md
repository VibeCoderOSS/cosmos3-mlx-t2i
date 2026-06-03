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

## Quality Defaults

The UI defaults to a quality-oriented mode:

- Resolution: `768 x 768`
- Steps: `50`
- Guidance: `4.0`
- Precision: Q8 affine weights
- QWeight cache: enabled

Lower-step preview runs remain possible, but Cosmos3 Super normally needs 40-60 steps for clean images. Guidance around 4 matches NVIDIA's example setting better than guidance 1.

Cosmos3 also benefits from structured JSON prompting. Valid JSON prompts are passed through unchanged so their own `resolution` and caption fields are preserved; plain text prompts still receive the legacy resolution template.

## CLI

Generate from the command line:

```sh
PYTHONPATH=backend .venv/bin/python -m cosmos_mlx generate \
  --model-path models/cosmos3-super-q8 \
  --prompt "A clean robotics laboratory with a metallic robot arm." \
  --output outputs/cosmos3-output.png \
  --height 768 \
  --width 768 \
  --steps 50 \
  --guidance 4 \
  --seed 123 \
  --cache-qweights
```

If memory is tight, retry with `--no-cache-qweights`. That is quality-neutral but slower.

Check environment:

```sh
PYTHONPATH=backend .venv/bin/python -m cosmos_mlx status
```

Inspect converted Q8 model:

```sh
PYTHONPATH=backend .venv/bin/python -m cosmos_mlx inspect --model-path models/cosmos3-super-q8
```

## Verification Status

- Full 64-layer MLX Metal generation has been verified at `768x768`, 50 steps, guidance 4.0, with Wan VAE decode.
- The Q8 weight cache is enabled by default for long quality runs and does not change sampling output math.
- The Wan VAE image decode follows the first-frame/chunk behavior needed for image-only generation.

## Notes

- This is image-only Text-to-Image. Video and audio paths are intentionally out of scope.
- The converter exposes Q8 only. Other precision modes are not part of this package.
- MLX Metal access is required for final image generation.
- The model weights and converted Q8 files are large and are excluded from git.

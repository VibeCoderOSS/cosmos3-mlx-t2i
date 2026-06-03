# Cosmos3 Super Q8 MLX Text-to-Image

Electron UI plus Python/MLX backend for running `nvidia/Cosmos3-Super-Text2Image` locally on Apple Silicon.

This repository does not include model weights. The setup script downloads the Hugging Face checkpoint into a local cache and converts the image-generation weights to a Q8 MLX layout.

## Hardware

Recommended:

- Apple Silicon Mac with MLX Metal support.
- 128 GB unified memory or more for the Super model.
- At least 230 GB free disk space for the Hugging Face cache plus Q8 output.
- macOS with `python3`, `npm`, and command line tools available.

## One-Line Setup

From the repository root:

```sh
bash scripts/setup_macos_q8.sh && npm run dev
```

That installs Node/Python dependencies, downloads `nvidia/Cosmos3-Super-Text2Image`, converts Q8 weights into `models/cosmos3-super-q8`, validates the runtime, and starts the Electron UI.

If Hugging Face denies access, log in first:

```sh
.venv/bin/huggingface-cli login
```

Then rerun the setup command.

## Current App

- Image-only text-to-image generation with Cosmos3 Super Q8 on MLX.
- ImageGen-Studio-style UI with Generation, Server API-Mode, Gallery, and Settings views.
- Default quality path: `1024x1024`, 60 steps, guidance 4.0.
- Suggested UI size presets are all `1024x1024` or higher because fine detail quality visibly improves at higher resolution.
- Plain prompts are wrapped into an expanded Cosmos-style JSON prompt with subject, scene, lighting, typography, resolution, and aspect-ratio fields. Valid JSON prompts pass through unchanged.
- Prompt tokenization follows the local model config and does not prepend an extra system prompt by default.
- The former `Experimental MLX path` UI switch has been removed. Q8 MLX generation is the normal path when the converted manifest is `inference_ready=true`.
- The App Memory pill reports app-observed memory, not system-wide memory pressure. It combines Electron process-tree RSS with fresh MLX Metal observations and keeps the last observed MLX peak visible for 10 minutes after generation events.

## Quality Notes

Cosmos3 Super is not useful at very low step counts except as a smoke test. For clean outputs, use:

- Resolution: `1024x1024` or higher.
- Steps: 40-60, with 60 as the UI/CLI/API default.
- Guidance: around 4.0.
- QWeight cache: enabled unless memory pressure forces `--no-cache-qweights`.

Lower resolutions such as `768x768` can work, but fine details like jewelry, small crowns, typography, skin texture, and fabric are more likely to degrade.

## CLI

Generate from the command line:

```sh
PYTHONPATH=backend .venv/bin/python -m cosmos_mlx generate \
  --model-path models/cosmos3-super-q8 \
  --prompt "A cinematic portrait of a crowned woman wearing a T-shirt reading Local AI is King." \
  --output outputs/cosmos3-output.png \
  --height 1024 \
  --width 1024 \
  --steps 60 \
  --guidance 4 \
  --seed 1143 \
  --cache-qweights
```

Run checks:

```sh
npm run check
```

Inspect environment:

```sh
PYTHONPATH=backend .venv/bin/python -m cosmos_mlx status
```

## Local API

Start the UI and enable the API tab, or autostart it:

```sh
COSMOS_API_AUTOSTART=1 COSMOS_API_PORT=7860 npm run dev
```

Endpoints:

- `GET /health`
- `GET /v1/models`
- `POST /v1/images/generations`

Example:

```sh
curl -X POST http://127.0.0.1:7860/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt":"A cinematic portrait of a crowned woman wearing a T-shirt reading Local AI is King.","width":1024,"height":1024,"steps":60,"guidance":4}'
```

Pass `structured_prompt:false` or a valid JSON prompt to bypass the structured prompt wrapper.

## Model Data

Generated local paths:

- `models/hf-cache`: Hugging Face snapshot cache.
- `models/cosmos3-super-q8`: converted Q8 MLX model.
- `outputs/`: generated PNGs.

These paths are ignored by git.

Expected Hugging Face repo:

```text
nvidia/Cosmos3-Super-Text2Image
```

The converter expects the Diffusers-style repo layout with:

- `model_index.json`
- `config.json`
- `model.safetensors.index.json`
- `transformer/`
- `vae/`
- tokenizer files at repo root or `text_tokenizer/`

## Port Status

The transformer port has verified building blocks for Q8 linear layers, RMSNorm, Cosmos3 MLP paths, Q8 attention projections, mRoPE, top-level projections, MLX latent patchify/unpatchify, full-latent CFG denoising, UniPC scheduler updates, and Wan VAE decode. Full 64-layer MLX Metal generation has been verified at `768x768`, 50 steps, guidance 4.0; the default quality path is now `1024x1024`, 60 steps, guidance 4.0.

See [docs/PORT_PLAN.md](docs/PORT_PLAN.md) for implementation details.

## Troubleshooting

If `transformers` fails with a UTF-8 decode error on an external macOS volume, remove generated AppleDouble metadata files:

```sh
find . -name '._*' -delete
```

If Electron is not installed yet, `npm run dev` will fail until `npm install` can reach the npm registry.

The Q8 converter can run before MLX has a working Metal device. Final image generation requires MLX Metal access; in the Codex sandbox this is unavailable.

# Cosmos3 Super T2I MLX Port Plan

Goal: run `nvidia/Cosmos3-Super-Text2Image` locally on an M4 Max with 128 GB unified memory, targeting under 10 minutes per image for the image-only text-to-image path.

## Requirements

- Image modality only: `num_frames=1`, `enable_sound=False`.
- Electron UI for local operation.
- MLX backend on Apple Silicon.
- Q8 weight-only quantization for the 65B transformer. Other precisions are intentionally not exposed.
- No fake image generation path. Generation must fail loudly until the real MLX forward path is ready.

## Architecture

The app is split into:

- Electron main process: opens the desktop window and starts backend jobs.
- Renderer: prompt, conversion, generation controls, log output, and image preview.
- Python backend: dependency checks, model conversion, and MLX inference pieces.

The backend uses JSON lines on stdout so Electron can stream progress without depending on a web server.

## Technical Path

1. Convert safetensors shards to MLX-compatible Q8 shards. Current workspace: NumPy affine Q8 packing and a safetensors fixture test are implemented, so offline weight conversion does not require Metal.
2. Implement the image-only packing path from Diffusers `Cosmos3OmniPipeline`. Current workspace: text and image mRoPE/sequence packing exists in `backend/cosmos_mlx/packing.py`.
3. Implement prompt tokenization and pre-denoising setup. Current workspace: `backend/cosmos_mlx/prompt.py` mirrors the Diffusers Cosmos3 prompt path for image mode, and `backend/cosmos_mlx/inference.py` now verifies model loading, prompt packing, and initial image latents before stopping at the missing forward pass.
4. Implement `Cosmos3OmniTransformer` in MLX:
   - text token embedding and packed sequence assembly. Current workspace: prompt packing and image-latent patchify are implemented; 720x1280 maps to 920 vision tokens with patch dimension 192.
   - 3D mRoPE. Current workspace: interleaved Cosmos3 mRoPE is implemented and checked against the Super `mrope_section=[24,20,20]`; preflight rotates GEN q/k projections with packed image-token positions.
   - causal understanding path
   - bidirectional generation path
   - separate MoT projections/MLPs/RMSNorm parameters
   - Q8 linear matmuls via `mx.quantized_matmul`
   Current workspace: `backend/cosmos_mlx/layers.py` contains Q8 linear wrappers, RMSNorm, and SiLU-gated MLP blocks for both UND (`mlp.*`) and GEN (`mlp_moe_gen.*`) pathways. Fixture and Super-structure checks verify the mappings.
   Current workspace also includes Q8 `proj_in`/`proj_out` with bias, Q8 attention q/k/v/out projections for UND and GEN, NumPy scaled attention, final UND/GEN norms, and the dense `time_embedder` MLP. A small dual-path decoder-layer probe now runs causal UND attention, GEN attention over UND+GEN keys/values, both MLP paths, final GEN norm, and patch-token prediction.
   Current workspace also includes MLX entry points for rotary application, scaled attention, UND/GEN attention projections, decoder layers, token embeddings, top-level projections, and patch-token prediction. These are statically checked but not Metal-executed in the Codex sandbox.
   Generate preflight executes a unified text+vision forward probe on Super weights and reads only the required text-embedding rows via safetensors slicing.
5. Wire scheduler-driven denoising:
   Current workspace: `backend/cosmos_mlx/scheduler.py` loads the local UniPC scheduler config, prepares Karras+Flow timesteps/sigmas, and implements stateful `flow_prediction` UniPC updates through solver order 2 for NumPy and MLX arrays.
   Current workspace: generate preflight feeds the transformer probe patch-token prediction through one UniPC scheduler update.
   Current workspace: `backend/cosmos_mlx/denoising.py` provides full-latent NumPy and MLX denoising helpers that patchify latents, call the text+vision transformer forward path, unpatchify predicted velocity, apply scheduler updates, and support conditional/unconditional CFG. The check runs a NumPy 2-step loop with Super-Q8 weights at 64x64 and `layer_count=0`; MLX entry points are statically checked because this sandbox cannot load a Metal device.
6. Implement or bridge Wan VAE decode.
   Current workspace: `backend/cosmos_mlx/vae.py` loads and validates the local `AutoencoderKLWan` config, indexes BF16 VAE weights without PyTorch, checks decoder tensor shapes, applies latent denormalization statistics, distinguishes raw decoder output from final RGB output, lazily loads selected decoder weights, and executes `post_quant_conv`, initial causal `decoder.conv_in`, decoder midblock, all four up blocks on minimal probes, output head, output unpatchify, and RGB `uint8`/PIL image postprocessing. NumPy and MLX full-decode entry points exist; 720x1280 Metal decode has been verified.
7. Validate first with `nvidia/Cosmos3-Nano`, then Super.
8. Tune:
   - steps: 20-35 first, 50 only if performance permits
   - guidance: measure `1.0` vs CFG two-pass
   - resolution: 720x1280 and 768-square before 1024-square

## Current Known Gaps

- Full-resolution 64-layer MLX transformer denoising has not been executed or verified on Metal yet.
- Full-resolution production Wan VAE decode has been executed on Metal at 720x1280.
- Wan VAE structure, latent denormalization, lazy tensor loading, initial decoder conv, decoder midblock, up blocks, output head, output unpatchify, and RGB image postprocessing are implemented as NumPy/reference pieces with matching MLX entry points.
- The scheduler port is wired into reusable NumPy and MLX multi-step CFG denoising loops, but not yet run at production resolution with all 64 transformer layers.
- MLX Metal execution cannot be verified inside the current Codex sandbox because no Metal device is exposed there; MLX entry points are present but need real-device execution on the M4 Max.
- Final generator wiring from denoised latents through MLX VAE decode to a written PNG is enabled for Q8 manifests after real-device verification.
- Tokenizer support currently depends on `transformers` being installed.
- Super conversion requires enough disk space for original BF16 shards and converted Q8 shards.
- The current external volume creates AppleDouble `._*` files inside `.venv`, which breaks `transformers` imports until those generated files are removed.

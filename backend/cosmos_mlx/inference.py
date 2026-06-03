from __future__ import annotations

import json
import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .denoising import denoise_image_loop_mlx
from .latents import patchify_latents, prepare_image_latents
from .model import Cosmos3T2IModel
from .prompt import pack_prompt
from .scheduler import Cosmos3UniPCScheduler
from .vae import WanVAEStore, save_vae_image_mlx


Emit = Callable[[dict], None]


def gb(value: int | float | None) -> float | None:
    if value is None:
        return None
    return round(float(value) / (1024**3), 2)


def mlx_memory_snapshot(mx_module=None) -> dict | None:
    try:
        mx = mx_module
        if mx is None:
            import mlx.core as mx

        active = int(mx.metal.get_active_memory())
        cache = int(mx.metal.get_cache_memory())
        peak = int(mx.metal.get_peak_memory())
    except Exception:
        return None
    current = active + cache
    peak_used = max(current, peak)
    return {
        "scope": "mlx-metal",
        "active_bytes": active,
        "cache_bytes": cache,
        "used_bytes": current,
        "peak_bytes": peak,
        "peak_used_bytes": peak_used,
        "active_gb": gb(active),
        "cache_gb": gb(cache),
        "used_gb": gb(current),
        "peak_gb": gb(peak),
        "peak_used_gb": gb(peak_used),
    }


@dataclass(frozen=True)
class GenerateOptions:
    model_path: str
    prompt: str
    output: str
    negative_prompt: str | None = None
    height: int = 1024
    width: int = 1024
    steps: int = 60
    guidance: float = 4.0
    seed: int = 1143
    enable_mlx_generation: bool = False
    layer_count: int | None = None
    preflight_only: bool = False
    cache_qweights: bool = True


def load_manifest(model_path: Path) -> dict:
    manifest_path = model_path / "mlx_manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"Missing MLX manifest: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_generation_options(options: GenerateOptions) -> None:
    if options.height % 16 != 0 or options.width % 16 != 0:
        raise RuntimeError("Cosmos3 image height and width must be multiples of 16.")
    if options.steps < 1:
        raise RuntimeError("steps must be at least 1.")
    if options.guidance < 1.0:
        raise RuntimeError("guidance must be >= 1.0.")
    if not options.prompt.strip():
        raise RuntimeError("prompt is required.")
    if options.layer_count is not None and options.layer_count < 0:
        raise RuntimeError("layer_count must be >= 0.")


def generate_image(options: GenerateOptions, emit: Emit) -> str:
    validate_generation_options(options)
    model_path = Path(options.model_path).expanduser().resolve()
    manifest = load_manifest(model_path)

    emit({"type": "progress", "stage": "load", "message": f"Loaded manifest for {manifest.get('model_id', model_path.name)}"})
    model = Cosmos3T2IModel.from_q8_model_dir(model_path)
    try:
        summary = model.summary()
        emit(
            {
                "type": "progress",
                "stage": "model",
                "message": (
                    f"{summary['num_hidden_layers']} layers, "
                    f"{summary['weights']['quantized_tensors']} Q8 tensors, "
                    f"{summary['weights']['weight_files']} shards"
                ),
            }
        )
        packed = pack_prompt(
            model_path,
            options.prompt,
            negative_prompt=options.negative_prompt,
            height=options.height,
            width=options.width,
        )
        emit(
            {
                "type": "progress",
                "stage": "prompt",
                "message": (
                    f"cond={len(packed.tokens.cond_input_ids)} tokens/"
                    f"{packed.cond_packed.sequence_length} packed, "
                    f"uncond={len(packed.tokens.uncond_input_ids)} tokens/"
                    f"{packed.uncond_packed.sequence_length} packed"
                ),
            }
        )
        latents = prepare_image_latents(
            height=options.height,
            width=options.width,
            seed=options.seed,
            channels=model.config.latent_channel,
            latent_downsample_factor=model.config.latent_downsample_factor,
            latent_patch_size=model.config.latent_patch_size,
        )
        emit(
            {
                "type": "progress",
                "stage": "latents",
                "message": (
                    f"shape={latents.shape}, patch_grid="
                    f"{latents.patch_height}x{latents.patch_width}, vision_tokens={latents.vision_tokens}"
                ),
            }
        )
        vae = WanVAEStore(model_path)
        vae.validate_decoder_structure()
        vae_shape = vae.decode_shape(latents.values)
        emit(
            {
                "type": "progress",
                "stage": "vae",
                "message": (
                    f"latents={vae_shape.latent_shape}, "
                    f"raw_decoded={vae_shape.raw_decoder_shape}, "
                    f"decoded={vae_shape.output_video_shape}"
                ),
            }
        )
        scheduler = Cosmos3UniPCScheduler.from_model_dir(model_path)
        schedule = scheduler.set_timesteps(options.steps)
        emit(
            {
                "type": "progress",
                "stage": "scheduler",
                "message": (
                    f"steps={schedule.num_inference_steps}, "
                    f"t0={int(schedule.timesteps[0])}, sigma0={float(schedule.sigmas[0]):.6f}, "
                    f"sigma_last={float(schedule.sigmas[-1]):.6f}"
                ),
            }
        )
        if options.steps < 30:
            emit(
                {
                    "type": "log",
                    "level": "warn",
                    "message": "Cosmos3 Super usually needs 40-60 steps for clean images; low-step runs are noisy smoke tests.",
                }
            )
        if options.guidance < 3.0:
            emit(
                {
                    "type": "log",
                    "level": "warn",
                    "message": "Guidance below 3 is not recommended for this checkpoint; use roughly 3-4 for quality runs.",
                }
            )
        patched = patchify_latents(latents.values, patch_size=model.config.latent_patch_size)
        emit(
            {
                "type": "progress",
                "stage": "patchify",
                "message": f"tokens={patched.tokens.shape}, patch_dim={patched.tokens.shape[-1]}",
            }
        )
        probe_tokens = patched.tokens[:, : min(2, patched.tokens.shape[1]), :]
        probe_timestep = float(schedule.timesteps[0])
        gen_start = packed.cond_packed.text.und_len
        gen_end = gen_start + probe_tokens.shape[1]
        und_probe_len = min(2, packed.cond_packed.text.und_len)
        probe_position_ids = np.concatenate(
            [
                packed.cond_packed.position_ids[:, :und_probe_len],
                packed.cond_packed.position_ids[:, gen_start:gen_end],
            ],
            axis=1,
        )
        forward_probe = model.forward_text_vision_numpy(
            input_ids=packed.tokens.cond_input_ids[:und_probe_len],
            patch_tokens=probe_tokens,
            position_ids=probe_position_ids,
            timestep=probe_timestep,
            layer_count=1,
        )
        scheduler_state = scheduler.init_state()
        denoised_probe_tokens = scheduler.step_numpy(
            forward_probe.pred_patch_tokens,
            probe_tokens,
            schedule,
            scheduler_state,
        )
        emit(
            {
                "type": "progress",
                "stage": "projection",
                "message": (
                    f"timestep={forward_probe.timestep:.0f}, layers={forward_probe.layers_run}, "
                    f"und={forward_probe.und_hidden.shape}, gen={forward_probe.gen_hidden.shape}, "
                    f"pred_patch={forward_probe.pred_patch_tokens.shape}"
                ),
            }
        )
        emit(
            {
                "type": "progress",
                "stage": "denoise_probe",
                "message": (
                    f"patch_tokens={probe_tokens.shape}, updated={denoised_probe_tokens.shape}, "
                    f"scheduler_step={scheduler_state.step_index}"
                ),
            }
        )
        if options.preflight_only:
            raise RuntimeError("Generation preflight completed.")

        final_generation_enabled = bool(manifest.get("inference_ready", False)) or options.enable_mlx_generation
        if not final_generation_enabled:
            raise RuntimeError(
                "Generation preflight completed, but final image generation is gated off until "
                "full-resolution 64-layer MLX denoising and Wan VAE decode are verified on Metal."
            )
        if options.enable_mlx_generation and not manifest.get("inference_ready", False):
            emit(
                {
                    "type": "log",
                    "level": "warn",
                    "message": "MLX image generation enabled before manifest inference_ready verification.",
                }
            )

        import mlx.core as mx

        try:
            mx.metal.reset_peak_memory()
        except Exception:
            pass
        model.weights.set_cache_mlx_quantized(options.cache_qweights)
        layer_message = "all layers" if options.layer_count is None else f"{options.layer_count} layers"
        emit(
            {
                "type": "progress",
                "stage": "denoise",
                "message": (
                    f"running {schedule.num_inference_steps} MLX steps at guidance={options.guidance:g}, "
                    f"{layer_message}, qweight_cache={'on' if options.cache_qweights else 'off'}"
                ),
                "memory": mlx_memory_snapshot(mx),
            }
        )
        eta_started: float | None = None
        last_step_time: float | None = None

        def emit_step(index: int, total: int, result) -> None:
            nonlocal eta_started, last_step_time
            now = time.perf_counter()
            if eta_started is None:
                eta_started = now
                last_step_time = now
                payload = {
                    "index": index,
                    "total": total,
                    "timestep": float(result.timestep),
                    "scheduler_step": result.scheduler_step,
                    "warmup": True,
                    "progress": index / total,
                }
                message = (
                    f"step {index}/{total}, timestep={result.timestep:.0f}, "
                    f"scheduler_step={result.scheduler_step}, warmup=done"
                )
            else:
                step_seconds = now - (last_step_time or now)
                measured_steps = max(index - 1, 1)
                elapsed = now - eta_started
                remaining = (elapsed / measured_steps) * (total - index)
                payload = {
                    "index": index,
                    "total": total,
                    "timestep": float(result.timestep),
                    "scheduler_step": result.scheduler_step,
                    "warmup": False,
                    "progress": index / total,
                    "step_seconds": step_seconds,
                    "elapsed_seconds": elapsed,
                    "eta_seconds": remaining,
                }
                message = (
                    f"step {index}/{total}, timestep={result.timestep:.0f}, "
                    f"scheduler_step={result.scheduler_step}, "
                    f"step={step_seconds:.1f}s, elapsed={elapsed:.1f}s, eta={remaining:.1f}s"
                )
            last_step_time = now
            emit(
                {
                    "type": "progress",
                    "stage": "denoise_step",
                    "message": message,
                    "memory": mlx_memory_snapshot(mx),
                    **payload,
                }
            )

        denoised = denoise_image_loop_mlx(
            model=model,
            packed_prompt=packed,
            latents=mx.array(latents.values),
            scheduler=scheduler,
            schedule=schedule,
            guidance=options.guidance,
            layer_count=options.layer_count,
            on_step=emit_step,
        )
        final_latents = denoised.latents
        mx.eval(final_latents)
        del denoised
        model.weights.close()
        model._token_embedding_mlx_cache.clear()
        model._rotary_mlx_cache.clear()
        gc.collect()
        mx.clear_cache()
        emit(
            {
                "type": "progress",
                "stage": "release",
                "message": "released transformer and QWeight caches before Wan VAE decode",
                "memory": mlx_memory_snapshot(mx),
            }
        )
        emit(
            {
                "type": "progress",
                "stage": "decode",
                "message": "decoding final latents with Wan VAE on MLX",
                "memory": mlx_memory_snapshot(mx),
            }
        )
        decoded_video = vae.decode_mlx(final_latents)
        image_path = save_vae_image_mlx(decoded_video, options.output)
        emit(
            {
                "type": "progress",
                "stage": "save",
                "message": f"wrote {image_path}",
                "memory": mlx_memory_snapshot(mx),
            }
        )
        return image_path
    finally:
        model.weights.close()

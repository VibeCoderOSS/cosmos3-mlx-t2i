from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .latents import PatchifiedLatents, PatchifiedLatentsMlx, patchify_latents, patchify_latents_mlx, unpatchify_latents, unpatchify_latents_mlx
from .model import Cosmos3T2IModel, TextContextMlx, TransformerForwardResult
from .packing import PackedT2ISequence
from .prompt import PackedPrompt
from .scheduler import Cosmos3UniPCScheduler, SchedulerState, SchedulerTimesteps


@dataclass(frozen=True)
class VelocityPredictionResult:
    velocity_latents: np.ndarray
    patch_tokens: np.ndarray
    pred_patch_tokens: np.ndarray
    transformer: TransformerForwardResult


@dataclass(frozen=True)
class DenoiseStepResult:
    latents: np.ndarray
    velocity_latents: np.ndarray
    patch_tokens: np.ndarray
    pred_patch_tokens: np.ndarray
    transformer: TransformerForwardResult
    scheduler_step: int


@dataclass(frozen=True)
class CFGDenoiseStepResult:
    latents: np.ndarray
    velocity_latents: np.ndarray
    cond: VelocityPredictionResult
    uncond: VelocityPredictionResult | None
    scheduler_step: int
    guidance: float
    timestep: float


@dataclass(frozen=True)
class DenoiseLoopResult:
    latents: np.ndarray
    steps: list[CFGDenoiseStepResult]
    scheduler_step: int


@dataclass(frozen=True)
class VelocityPredictionMlxResult:
    velocity_latents: Any
    patch_tokens: Any
    pred_patch_tokens: Any


@dataclass(frozen=True)
class CFGDenoiseStepMlxResult:
    latents: Any
    velocity_latents: Any
    cond: VelocityPredictionMlxResult
    uncond: VelocityPredictionMlxResult | None
    scheduler_step: int
    guidance: float
    timestep: float


@dataclass(frozen=True)
class DenoiseLoopMlxResult:
    latents: Any
    steps: list[CFGDenoiseStepMlxResult]
    scheduler_step: int


def predict_image_velocity_numpy(
    *,
    model: Cosmos3T2IModel,
    input_ids: list[int] | np.ndarray,
    packed: PackedT2ISequence,
    latents: np.ndarray,
    timestep: float,
    layer_count: int | None = None,
) -> VelocityPredictionResult:
    patched = patchify_latents(latents, patch_size=model.config.latent_patch_size)
    transformer = model.forward_text_vision_numpy(
        input_ids=input_ids,
        patch_tokens=patched.tokens,
        position_ids=packed.position_ids,
        timestep=timestep,
        layer_count=layer_count,
    )
    velocity_patched = PatchifiedLatents(
        tokens=transformer.pred_patch_tokens,
        original_shape=patched.original_shape,
        padded_height=patched.padded_height,
        padded_width=patched.padded_width,
        patch_size=patched.patch_size,
    )
    velocity_latents = unpatchify_latents(velocity_patched)
    return VelocityPredictionResult(
        velocity_latents=velocity_latents,
        patch_tokens=patched.tokens,
        pred_patch_tokens=transformer.pred_patch_tokens,
        transformer=transformer,
    )


def denoise_image_step_numpy(
    *,
    model: Cosmos3T2IModel,
    input_ids: list[int] | np.ndarray,
    packed: PackedT2ISequence,
    latents: np.ndarray,
    scheduler: Cosmos3UniPCScheduler,
    schedule: SchedulerTimesteps,
    state: SchedulerState,
    timestep: float,
    layer_count: int | None = None,
) -> DenoiseStepResult:
    prediction = predict_image_velocity_numpy(
        model=model,
        input_ids=input_ids,
        packed=packed,
        latents=latents,
        timestep=timestep,
        layer_count=layer_count,
    )
    next_latents = scheduler.step_numpy(
        prediction.velocity_latents,
        latents,
        schedule,
        state,
    )
    return DenoiseStepResult(
        latents=next_latents,
        velocity_latents=prediction.velocity_latents,
        patch_tokens=prediction.patch_tokens,
        pred_patch_tokens=prediction.pred_patch_tokens,
        transformer=prediction.transformer,
        scheduler_step=state.step_index,
    )


def denoise_image_cfg_step_numpy(
    *,
    model: Cosmos3T2IModel,
    packed_prompt: PackedPrompt,
    latents: np.ndarray,
    scheduler: Cosmos3UniPCScheduler,
    schedule: SchedulerTimesteps,
    state: SchedulerState,
    timestep: float,
    guidance: float,
    layer_count: int | None = None,
) -> CFGDenoiseStepResult:
    cond = predict_image_velocity_numpy(
        model=model,
        input_ids=packed_prompt.tokens.cond_input_ids,
        packed=packed_prompt.cond_packed,
        latents=latents,
        timestep=timestep,
        layer_count=layer_count,
    )
    uncond = None
    velocity = cond.velocity_latents
    if guidance != 1.0:
        uncond = predict_image_velocity_numpy(
            model=model,
            input_ids=packed_prompt.tokens.uncond_input_ids,
            packed=packed_prompt.uncond_packed,
            latents=latents,
            timestep=timestep,
            layer_count=layer_count,
        )
        velocity = uncond.velocity_latents + guidance * (cond.velocity_latents - uncond.velocity_latents)

    next_latents = scheduler.step_numpy(
        velocity.astype(np.float32),
        latents,
        schedule,
        state,
    )
    return CFGDenoiseStepResult(
        latents=next_latents,
        velocity_latents=velocity.astype(np.float32),
        cond=cond,
        uncond=uncond,
        scheduler_step=state.step_index,
        guidance=guidance,
        timestep=timestep,
    )


def denoise_image_loop_numpy(
    *,
    model: Cosmos3T2IModel,
    packed_prompt: PackedPrompt,
    latents: np.ndarray,
    scheduler: Cosmos3UniPCScheduler,
    schedule: SchedulerTimesteps,
    guidance: float,
    layer_count: int | None = None,
    max_steps: int | None = None,
) -> DenoiseLoopResult:
    state = scheduler.init_state()
    current = latents.astype(np.float32)
    steps: list[CFGDenoiseStepResult] = []
    total_steps = schedule.num_inference_steps if max_steps is None else min(max_steps, schedule.num_inference_steps)
    for step_number in range(1, total_steps + 1):
        timestep = float(schedule.timesteps[state.step_index])
        result = denoise_image_cfg_step_numpy(
            model=model,
            packed_prompt=packed_prompt,
            latents=current,
            scheduler=scheduler,
            schedule=schedule,
            state=state,
            timestep=timestep,
            guidance=guidance,
            layer_count=layer_count,
        )
        current = result.latents
        steps.append(result)
    return DenoiseLoopResult(
        latents=current,
        steps=steps,
        scheduler_step=state.step_index,
    )


def predict_image_velocity_mlx(
    *,
    model: Cosmos3T2IModel,
    input_ids: list[int] | np.ndarray,
    packed: PackedT2ISequence,
    latents,
    timestep: float,
    layer_count: int | None = None,
    text_context: TextContextMlx | None = None,
) -> VelocityPredictionMlxResult:
    patched = patchify_latents_mlx(latents, patch_size=model.config.latent_patch_size)
    if text_context is None:
        pred_patch_tokens = model.forward_text_vision_mlx(
            input_ids=input_ids,
            patch_tokens=patched.tokens,
            position_ids=packed.position_ids,
            timestep=timestep,
            layer_count=layer_count,
        )
    else:
        pred_patch_tokens = model.forward_vision_with_text_context_mlx(
            patch_tokens=patched.tokens,
            position_ids=packed.position_ids,
            timestep=timestep,
            text_context=text_context,
        )
    velocity_patched = PatchifiedLatentsMlx(
        tokens=pred_patch_tokens,
        original_shape=patched.original_shape,
        padded_height=patched.padded_height,
        padded_width=patched.padded_width,
        patch_size=patched.patch_size,
    )
    velocity_latents = unpatchify_latents_mlx(velocity_patched)
    return VelocityPredictionMlxResult(
        velocity_latents=velocity_latents,
        patch_tokens=patched.tokens,
        pred_patch_tokens=pred_patch_tokens,
    )


def denoise_image_cfg_step_mlx(
    *,
    model: Cosmos3T2IModel,
    packed_prompt: PackedPrompt,
    latents,
    scheduler: Cosmos3UniPCScheduler,
    schedule: SchedulerTimesteps,
    state: SchedulerState,
    timestep: float,
    guidance: float,
    layer_count: int | None = None,
    cond_text_context: TextContextMlx | None = None,
    uncond_text_context: TextContextMlx | None = None,
) -> CFGDenoiseStepMlxResult:
    import mlx.core as mx

    cond = predict_image_velocity_mlx(
        model=model,
        input_ids=packed_prompt.tokens.cond_input_ids,
        packed=packed_prompt.cond_packed,
        latents=latents,
        timestep=timestep,
        layer_count=layer_count,
        text_context=cond_text_context,
    )
    uncond = None
    velocity = cond.velocity_latents
    if guidance != 1.0:
        uncond = predict_image_velocity_mlx(
            model=model,
            input_ids=packed_prompt.tokens.uncond_input_ids,
            packed=packed_prompt.uncond_packed,
            latents=latents,
            timestep=timestep,
            layer_count=layer_count,
            text_context=uncond_text_context,
        )
        velocity = uncond.velocity_latents + guidance * (cond.velocity_latents - uncond.velocity_latents)

    next_latents = scheduler.step_mlx(
        velocity.astype(mx.float32),
        latents,
        schedule,
        state,
    )
    return CFGDenoiseStepMlxResult(
        latents=next_latents,
        velocity_latents=velocity.astype(mx.float32),
        cond=cond,
        uncond=uncond,
        scheduler_step=state.step_index,
        guidance=guidance,
        timestep=timestep,
    )


def denoise_image_loop_mlx(
    *,
    model: Cosmos3T2IModel,
    packed_prompt: PackedPrompt,
    latents,
    scheduler: Cosmos3UniPCScheduler,
    schedule: SchedulerTimesteps,
    guidance: float,
    layer_count: int | None = None,
    max_steps: int | None = None,
    on_step: Callable[[int, int, CFGDenoiseStepMlxResult], None] | None = None,
    keep_steps: bool = False,
) -> DenoiseLoopMlxResult:
    import mlx.core as mx

    state = scheduler.init_state()
    current = latents.astype(mx.float32)
    steps: list[CFGDenoiseStepMlxResult] = []
    total_steps = schedule.num_inference_steps if max_steps is None else min(max_steps, schedule.num_inference_steps)
    cond_text_context = model.precompute_text_context_mlx(
        input_ids=packed_prompt.tokens.cond_input_ids,
        position_ids=packed_prompt.cond_packed.position_ids,
        layer_count=layer_count,
    )
    uncond_text_context = None
    if guidance != 1.0:
        uncond_text_context = model.precompute_text_context_mlx(
            input_ids=packed_prompt.tokens.uncond_input_ids,
            position_ids=packed_prompt.uncond_packed.position_ids,
            layer_count=layer_count,
        )
    for step_number in range(1, total_steps + 1):
        timestep = float(schedule.timesteps[state.step_index])
        result = denoise_image_cfg_step_mlx(
            model=model,
            packed_prompt=packed_prompt,
            latents=current,
            scheduler=scheduler,
            schedule=schedule,
            state=state,
            timestep=timestep,
            guidance=guidance,
            layer_count=layer_count,
            cond_text_context=cond_text_context,
            uncond_text_context=uncond_text_context,
        )
        current = result.latents
        mx.eval(current)
        mx.clear_cache()
        if keep_steps:
            steps.append(result)
        if on_step is not None:
            on_step(step_number, total_steps, result)
    return DenoiseLoopMlxResult(
        latents=current,
        steps=steps,
        scheduler_step=state.step_index,
    )

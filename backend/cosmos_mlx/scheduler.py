from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Cosmos3UniPCConfig:
    num_train_timesteps: int = 1000
    beta_start: float = 0.0001
    beta_end: float = 0.02
    beta_schedule: str = "linear"
    flow_shift: float = 3.0
    sigma_min: float | None = 0.147
    sigma_max: float | None = 200.0
    solver_order: int = 2
    solver_type: str = "bh2"
    prediction_type: str = "flow_prediction"
    predict_x0: bool = True
    timestep_spacing: str = "linspace"
    steps_offset: int = 0
    final_sigmas_type: str = "zero"
    use_flow_sigmas: bool = True
    use_karras_sigmas: bool = True
    use_dynamic_shifting: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "Cosmos3UniPCConfig":
        fields = cls.__dataclass_fields__
        values = {name: data[name] for name in fields if name in data}
        return cls(**values)


@dataclass(frozen=True)
class SchedulerTimesteps:
    timesteps: np.ndarray
    sigmas: np.ndarray

    @property
    def num_inference_steps(self) -> int:
        return int(self.timesteps.shape[0])


@dataclass
class SchedulerState:
    model_outputs: list[np.ndarray | None]
    timestep_list: list[int | None]
    lower_order_nums: int = 0
    last_sample: np.ndarray | None = None
    step_index: int = 0
    this_order: int = 1


def load_scheduler_config(model_dir: str | Path) -> Cosmos3UniPCConfig:
    path = Path(model_dir).expanduser().resolve() / "scheduler" / "scheduler_config.json"
    if not path.exists():
        raise RuntimeError(f"Missing scheduler config: {path}")
    return Cosmos3UniPCConfig.from_dict(json.loads(path.read_text()))


class Cosmos3UniPCScheduler:
    def __init__(self, config: Cosmos3UniPCConfig):
        self.config = config
        self.betas = self._make_betas()
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = np.cumprod(self.alphas, axis=0).astype(np.float64)
        self.training_sigmas = np.sqrt((1.0 - self.alphas_cumprod) / self.alphas_cumprod)

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "Cosmos3UniPCScheduler":
        return cls(load_scheduler_config(model_dir))

    def _make_betas(self) -> np.ndarray:
        if self.config.beta_schedule == "linear":
            return np.linspace(
                self.config.beta_start,
                self.config.beta_end,
                self.config.num_train_timesteps,
                dtype=np.float64,
            )
        if self.config.beta_schedule == "scaled_linear":
            return np.linspace(
                self.config.beta_start**0.5,
                self.config.beta_end**0.5,
                self.config.num_train_timesteps,
                dtype=np.float64,
            ) ** 2
        raise NotImplementedError(f"Unsupported beta_schedule: {self.config.beta_schedule}")

    def _base_timesteps(self, num_inference_steps: int) -> np.ndarray:
        if self.config.timestep_spacing == "linspace":
            return (
                np.linspace(0, self.config.num_train_timesteps - 1, num_inference_steps + 1)
                .round()[::-1][:-1]
                .copy()
                .astype(np.int64)
            )
        if self.config.timestep_spacing == "leading":
            step_ratio = self.config.num_train_timesteps // (num_inference_steps + 1)
            timesteps = (np.arange(0, num_inference_steps + 1) * step_ratio).round()[::-1][:-1].copy().astype(np.int64)
            return timesteps + self.config.steps_offset
        if self.config.timestep_spacing == "trailing":
            step_ratio = self.config.num_train_timesteps / num_inference_steps
            return (np.arange(self.config.num_train_timesteps, 0, -step_ratio).round().copy().astype(np.int64) - 1)
        raise ValueError(f"Unsupported timestep_spacing: {self.config.timestep_spacing}")

    def _convert_to_karras(self, in_sigmas: np.ndarray, num_inference_steps: int) -> np.ndarray:
        sigma_min = self.config.sigma_min if self.config.sigma_min is not None else float(in_sigmas[-1])
        sigma_max = self.config.sigma_max if self.config.sigma_max is not None else float(in_sigmas[0])
        rho = 7.0
        ramp = np.linspace(0, 1, num_inference_steps, dtype=np.float64)
        min_inv_rho = sigma_min ** (1 / rho)
        max_inv_rho = sigma_max ** (1 / rho)
        return (max_inv_rho + ramp * (min_inv_rho - max_inv_rho)) ** rho

    def set_timesteps(self, num_inference_steps: int) -> SchedulerTimesteps:
        if num_inference_steps < 1:
            raise ValueError("num_inference_steps must be at least 1.")
        timesteps = self._base_timesteps(num_inference_steps)
        sigmas = self.training_sigmas.astype(np.float64)

        if self.config.use_karras_sigmas:
            sigmas = np.flip(sigmas).copy()
            sigmas = self._convert_to_karras(sigmas, num_inference_steps)
            if self.config.use_flow_sigmas:
                sigmas = sigmas / (sigmas + 1.0)
                timesteps = sigmas * self.config.num_train_timesteps
        elif self.config.use_flow_sigmas:
            sigmas = np.linspace(1, 1 / self.config.num_train_timesteps, num_inference_steps + 1, dtype=np.float64)[:-1]
            if self.config.use_dynamic_shifting:
                raise NotImplementedError("Dynamic scheduler shifting is not implemented for this port.")
            sigmas = self.config.flow_shift * sigmas / (1.0 + (self.config.flow_shift - 1.0) * sigmas)
            eps = 1e-6
            if np.fabs(sigmas[0] - 1.0) < eps:
                sigmas[0] -= eps
            timesteps = sigmas * self.config.num_train_timesteps
        else:
            sigmas = np.interp(timesteps, np.arange(0, len(sigmas)), sigmas)

        if self.config.final_sigmas_type == "zero":
            sigma_last = 0.0
        elif self.config.final_sigmas_type == "sigma_min":
            sigma_last = float(sigmas[-1])
        else:
            raise ValueError(f"Unsupported final_sigmas_type: {self.config.final_sigmas_type}")

        return SchedulerTimesteps(
            timesteps=timesteps.astype(np.int64),
            sigmas=np.concatenate([sigmas, np.array([sigma_last], dtype=np.float64)]).astype(np.float32),
        )

    def init_state(self) -> SchedulerState:
        return SchedulerState(
            model_outputs=[None] * self.config.solver_order,
            timestep_list=[None] * self.config.solver_order,
        )

    def alpha_sigma(self, sigma: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sigma_array = np.asarray(sigma, dtype=np.float32)
        if self.config.use_flow_sigmas:
            return 1.0 - sigma_array, sigma_array
        alpha = 1.0 / np.sqrt(sigma_array**2 + 1.0)
        return alpha, sigma_array * alpha

    def _lambda_at(self, schedule: SchedulerTimesteps, step_index: int) -> np.ndarray:
        alpha, sigma = self.alpha_sigma(schedule.sigmas[step_index])
        return self._lambda_from_alpha_sigma(alpha, sigma)

    @staticmethod
    def _lambda_from_alpha_sigma(alpha: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log(alpha) - np.log(sigma)

    def convert_flow_prediction_numpy(
        self,
        model_output: np.ndarray,
        sample: np.ndarray,
        schedule: SchedulerTimesteps,
        step_index: int,
    ) -> np.ndarray:
        if self.config.prediction_type != "flow_prediction" or not self.config.predict_x0:
            raise NotImplementedError("Only predict_x0 flow_prediction conversion is implemented.")
        sigma = np.float32(schedule.sigmas[step_index])
        return sample.astype(np.float32) - sigma * model_output.astype(np.float32)

    def convert_flow_prediction_mlx(
        self,
        model_output,
        sample,
        schedule: SchedulerTimesteps,
        step_index: int,
    ):
        import mlx.core as mx

        if self.config.prediction_type != "flow_prediction" or not self.config.predict_x0:
            raise NotImplementedError("Only predict_x0 flow_prediction conversion is implemented.")
        sigma = np.float32(schedule.sigmas[step_index])
        return sample.astype(mx.float32) - sigma * model_output.astype(mx.float32)

    def _predictor_update_numpy(
        self,
        sample: np.ndarray,
        schedule: SchedulerTimesteps,
        state: SchedulerState,
        order: int,
    ) -> np.ndarray:
        step_index = state.step_index
        m0 = state.model_outputs[-1]
        if m0 is None:
            raise RuntimeError("Predictor update requires the current converted model output.")
        sigma_current = schedule.sigmas[step_index]
        sigma_next = schedule.sigmas[step_index + 1]
        alpha_next, sigma_next_t = self.alpha_sigma(sigma_next)
        alpha_current, sigma_current_t = self.alpha_sigma(sigma_current)
        lambda_next = self._lambda_from_alpha_sigma(alpha_next, sigma_next_t)
        lambda_current = self._lambda_from_alpha_sigma(alpha_current, sigma_current_t)
        h = lambda_next - lambda_current
        hh = -h
        h_phi_1 = np.expm1(hh)
        b_h = self._b_h(hh)
        x_t = (sigma_next_t / sigma_current_t) * sample.astype(np.float32) - alpha_next * h_phi_1 * m0

        if order > 1:
            d1s: list[np.ndarray] = []
            for idx in range(1, order):
                previous_output = state.model_outputs[-(idx + 1)]
                if previous_output is None:
                    continue
                lambda_previous = self._lambda_at(schedule, step_index - idx)
                rk = (lambda_previous - lambda_current) / h
                d1s.append((previous_output - m0) / rk.astype(np.float32))
            if d1s:
                if order == 2:
                    pred_res = 0.5 * d1s[0]
                else:
                    raise NotImplementedError("Only solver_order<=2 is implemented for UniPC predictor.")
                x_t = x_t - alpha_next * b_h * pred_res
        return x_t.astype(np.float32)

    def _predictor_update_mlx(
        self,
        sample,
        schedule: SchedulerTimesteps,
        state: SchedulerState,
        order: int,
    ):
        import mlx.core as mx

        step_index = state.step_index
        m0 = state.model_outputs[-1]
        if m0 is None:
            raise RuntimeError("Predictor update requires the current converted model output.")
        sigma_current = schedule.sigmas[step_index]
        sigma_next = schedule.sigmas[step_index + 1]
        alpha_next, sigma_next_t = self.alpha_sigma(sigma_next)
        alpha_current, sigma_current_t = self.alpha_sigma(sigma_current)
        lambda_next = self._lambda_from_alpha_sigma(alpha_next, sigma_next_t)
        lambda_current = self._lambda_from_alpha_sigma(alpha_current, sigma_current_t)
        h = float(lambda_next - lambda_current)
        hh = -h
        h_phi_1 = float(np.expm1(hh))
        b_h = float(self._b_h(np.asarray(hh, dtype=np.float32)))
        sigma_ratio = float(sigma_next_t / sigma_current_t)
        alpha_next_f = float(alpha_next)
        x_t = sigma_ratio * sample.astype(mx.float32) - alpha_next_f * h_phi_1 * m0

        if order > 1:
            d1s = []
            for idx in range(1, order):
                previous_output = state.model_outputs[-(idx + 1)]
                if previous_output is None:
                    continue
                lambda_previous = self._lambda_at(schedule, step_index - idx)
                rk = float((lambda_previous - lambda_current) / h)
                d1s.append((previous_output - m0) / rk)
            if d1s:
                if order == 2:
                    pred_res = 0.5 * d1s[0]
                else:
                    raise NotImplementedError("Only solver_order<=2 is implemented for UniPC predictor.")
                x_t = x_t - alpha_next_f * b_h * pred_res
        return x_t.astype(mx.float32)

    def _corrector_update_numpy(
        self,
        this_model_output: np.ndarray,
        last_sample: np.ndarray,
        this_sample: np.ndarray,
        schedule: SchedulerTimesteps,
        state: SchedulerState,
        order: int,
    ) -> np.ndarray:
        step_index = state.step_index
        m0 = state.model_outputs[-1]
        if m0 is None:
            raise RuntimeError("Corrector update requires a previous converted model output.")
        sigma_current = schedule.sigmas[step_index]
        sigma_previous = schedule.sigmas[step_index - 1]
        alpha_current, sigma_current_t = self.alpha_sigma(sigma_current)
        alpha_previous, sigma_previous_t = self.alpha_sigma(sigma_previous)
        lambda_current = self._lambda_from_alpha_sigma(alpha_current, sigma_current_t)
        lambda_previous = self._lambda_from_alpha_sigma(alpha_previous, sigma_previous_t)
        h = lambda_current - lambda_previous
        hh = -h
        h_phi_1 = np.expm1(hh)
        b_h = self._b_h(hh)
        x_t = (sigma_current_t / sigma_previous_t) * last_sample.astype(np.float32) - alpha_current * h_phi_1 * m0

        d1s: list[np.ndarray] = []
        rks: list[float] = []
        if order > 1:
            for idx in range(1, order):
                previous_output = state.model_outputs[-(idx + 1)]
                if previous_output is None:
                    continue
                lambda_si = self._lambda_at(schedule, step_index - (idx + 1))
                rk = (lambda_si - lambda_previous) / h
                rks.append(float(rk))
                d1s.append((previous_output - m0) / rk.astype(np.float32))
        if d1s:
            if order != 2:
                raise NotImplementedError("Only solver_order<=2 is implemented for UniPC corrector.")
            rhos_c = self._corrector_rhos_order2(rks[0], float(hh), float(b_h))
            corr_res = rhos_c[0] * d1s[0]
            this_coeff = rhos_c[1]
        else:
            corr_res = 0.0
            this_coeff = 0.5
        d1_t = this_model_output.astype(np.float32) - m0
        return (x_t - alpha_current * b_h * (corr_res + this_coeff * d1_t)).astype(np.float32)

    def _corrector_update_mlx(
        self,
        this_model_output,
        last_sample,
        this_sample,
        schedule: SchedulerTimesteps,
        state: SchedulerState,
        order: int,
    ):
        import mlx.core as mx

        step_index = state.step_index
        m0 = state.model_outputs[-1]
        if m0 is None:
            raise RuntimeError("Corrector update requires a previous converted model output.")
        sigma_current = schedule.sigmas[step_index]
        sigma_previous = schedule.sigmas[step_index - 1]
        alpha_current, sigma_current_t = self.alpha_sigma(sigma_current)
        alpha_previous, sigma_previous_t = self.alpha_sigma(sigma_previous)
        lambda_current = self._lambda_from_alpha_sigma(alpha_current, sigma_current_t)
        lambda_previous = self._lambda_from_alpha_sigma(alpha_previous, sigma_previous_t)
        h = float(lambda_current - lambda_previous)
        hh = -h
        h_phi_1 = float(np.expm1(hh))
        b_h = float(self._b_h(np.asarray(hh, dtype=np.float32)))
        sigma_ratio = float(sigma_current_t / sigma_previous_t)
        alpha_current_f = float(alpha_current)
        x_t = sigma_ratio * last_sample.astype(mx.float32) - alpha_current_f * h_phi_1 * m0

        d1s = []
        rks: list[float] = []
        if order > 1:
            for idx in range(1, order):
                previous_output = state.model_outputs[-(idx + 1)]
                if previous_output is None:
                    continue
                lambda_si = self._lambda_at(schedule, step_index - (idx + 1))
                rk = float((lambda_si - lambda_previous) / h)
                rks.append(rk)
                d1s.append((previous_output - m0) / rk)
        if d1s:
            if order != 2:
                raise NotImplementedError("Only solver_order<=2 is implemented for UniPC corrector.")
            rhos_c = self._corrector_rhos_order2(rks[0], hh, b_h)
            corr_res = rhos_c[0] * d1s[0]
            this_coeff = rhos_c[1]
        else:
            corr_res = 0.0
            this_coeff = 0.5
        d1_t = this_model_output.astype(mx.float32) - m0
        return (x_t - alpha_current_f * b_h * (corr_res + this_coeff * d1_t)).astype(mx.float32)

    def _b_h(self, hh: np.ndarray) -> np.ndarray:
        if self.config.solver_type == "bh1":
            return hh
        if self.config.solver_type == "bh2":
            return np.expm1(hh)
        raise NotImplementedError(f"Unsupported solver_type: {self.config.solver_type}")

    def _corrector_rhos_order2(self, rk: float, hh: float, b_h: float) -> np.ndarray:
        h_phi_1 = np.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1.0
        b1 = h_phi_k / b_h
        h_phi_k = h_phi_k / hh - 0.5
        b2 = h_phi_k * 2.0 / b_h
        matrix = np.array([[1.0, 1.0], [rk, 1.0]], dtype=np.float64)
        rhs = np.array([b1, b2], dtype=np.float64)
        return np.linalg.solve(matrix, rhs).astype(np.float32)

    def first_order_step_numpy(
        self,
        model_output: np.ndarray,
        sample: np.ndarray,
        schedule: SchedulerTimesteps,
        step_index: int = 0,
    ) -> np.ndarray:
        if step_index < 0 or step_index >= schedule.num_inference_steps:
            raise IndexError(f"step_index out of range: {step_index}")
        state = self.init_state()
        state.step_index = step_index
        state.model_outputs[-1] = self.convert_flow_prediction_numpy(model_output, sample, schedule, step_index)
        return self._predictor_update_numpy(sample, schedule, state, order=1)

    def first_order_step_mlx(
        self,
        model_output,
        sample,
        schedule: SchedulerTimesteps,
        step_index: int = 0,
    ):
        if step_index < 0 or step_index >= schedule.num_inference_steps:
            raise IndexError(f"step_index out of range: {step_index}")
        state = self.init_state()
        state.step_index = step_index
        state.model_outputs[-1] = self.convert_flow_prediction_mlx(model_output, sample, schedule, step_index)
        return self._predictor_update_mlx(sample, schedule, state, order=1)

    def step_numpy(
        self,
        model_output: np.ndarray,
        sample: np.ndarray,
        schedule: SchedulerTimesteps,
        state: SchedulerState,
    ) -> np.ndarray:
        if state.step_index < 0 or state.step_index >= schedule.num_inference_steps:
            raise IndexError(f"step_index out of range: {state.step_index}")
        converted = self.convert_flow_prediction_numpy(model_output, sample, schedule, state.step_index)
        use_corrector = state.step_index > 0 and state.last_sample is not None
        if use_corrector:
            sample = self._corrector_update_numpy(
                converted,
                state.last_sample,
                sample,
                schedule,
                state,
                order=state.this_order,
            )

        for index in range(self.config.solver_order - 1):
            state.model_outputs[index] = state.model_outputs[index + 1]
            state.timestep_list[index] = state.timestep_list[index + 1]
        state.model_outputs[-1] = converted
        state.timestep_list[-1] = int(schedule.timesteps[state.step_index])

        this_order = min(self.config.solver_order, schedule.num_inference_steps - state.step_index)
        state.this_order = min(this_order, state.lower_order_nums + 1)
        state.last_sample = sample
        prev_sample = self._predictor_update_numpy(sample, schedule, state, order=state.this_order)
        if state.lower_order_nums < self.config.solver_order:
            state.lower_order_nums += 1
        state.step_index += 1
        return prev_sample.astype(np.float32)

    def step_mlx(
        self,
        model_output,
        sample,
        schedule: SchedulerTimesteps,
        state: SchedulerState,
    ):
        if state.step_index < 0 or state.step_index >= schedule.num_inference_steps:
            raise IndexError(f"step_index out of range: {state.step_index}")
        converted = self.convert_flow_prediction_mlx(model_output, sample, schedule, state.step_index)
        use_corrector = state.step_index > 0 and state.last_sample is not None
        if use_corrector:
            sample = self._corrector_update_mlx(
                converted,
                state.last_sample,
                sample,
                schedule,
                state,
                order=state.this_order,
            )

        for index in range(self.config.solver_order - 1):
            state.model_outputs[index] = state.model_outputs[index + 1]
            state.timestep_list[index] = state.timestep_list[index + 1]
        state.model_outputs[-1] = converted
        state.timestep_list[-1] = int(schedule.timesteps[state.step_index])

        this_order = min(self.config.solver_order, schedule.num_inference_steps - state.step_index)
        state.this_order = min(this_order, state.lower_order_nums + 1)
        state.last_sample = sample
        prev_sample = self._predictor_update_mlx(sample, schedule, state, order=state.this_order)
        if state.lower_order_nums < self.config.solver_order:
            state.lower_order_nums += 1
        state.step_index += 1
        return prev_sample

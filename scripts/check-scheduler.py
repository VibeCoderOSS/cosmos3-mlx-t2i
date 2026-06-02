from __future__ import annotations

import numpy as np

from cosmos_mlx.scheduler import Cosmos3UniPCScheduler


def main() -> int:
    scheduler = Cosmos3UniPCScheduler.from_model_dir("models/cosmos3-super-q8")
    assert scheduler.config.prediction_type == "flow_prediction"
    assert scheduler.config.use_karras_sigmas is True
    assert scheduler.config.use_flow_sigmas is True
    assert scheduler.config.solver_order == 2

    schedule = scheduler.set_timesteps(4)
    assert schedule.timesteps.tolist() == [995, 973, 798, 128]
    np.testing.assert_allclose(
        schedule.sigmas,
        np.array([0.99502486, 0.9736331, 0.7985969, 0.12816042, 0.0], dtype=np.float32),
        rtol=1e-5,
        atol=1e-6,
    )

    sample = np.ones((1, 2, 3), dtype=np.float32)
    model_output = np.full((1, 2, 3), 0.25, dtype=np.float32)
    x0 = scheduler.convert_flow_prediction_numpy(model_output, sample, schedule, 0)
    np.testing.assert_allclose(x0, np.full_like(sample, 0.75124377), rtol=1e-6, atol=1e-6)

    prev = scheduler.first_order_step_numpy(model_output, sample, schedule, 0)
    sigma_current = schedule.sigmas[0]
    sigma_next = schedule.sigmas[1]
    alpha_next, sigma_next_t = scheduler.alpha_sigma(sigma_next)
    alpha_current, sigma_current_t = scheduler.alpha_sigma(sigma_current)
    h = (np.log(alpha_next) - np.log(sigma_next_t)) - (np.log(alpha_current) - np.log(sigma_current_t))
    expected = (sigma_next_t / sigma_current_t) * sample - alpha_next * np.expm1(-h) * x0
    np.testing.assert_allclose(prev, expected.astype(np.float32), rtol=1e-6, atol=1e-6)

    state = scheduler.init_state()
    step0 = scheduler.step_numpy(model_output, sample, schedule, state)
    np.testing.assert_allclose(step0, prev, rtol=1e-6, atol=1e-6)
    assert state.step_index == 1
    assert state.lower_order_nums == 1
    assert state.this_order == 1

    step1_model_output = np.full((1, 2, 3), 0.125, dtype=np.float32)
    step1 = scheduler.step_numpy(step1_model_output, step0, schedule, state)
    assert step1.shape == sample.shape
    assert np.isfinite(step1).all()
    assert state.step_index == 2
    assert state.lower_order_nums == 2
    assert state.this_order == 2
    assert not np.allclose(step1, step0)
    step2_model_output = np.full((1, 2, 3), 0.0625, dtype=np.float32)
    step2 = scheduler.step_numpy(step2_model_output, step1, schedule, state)
    assert step2.shape == sample.shape
    assert np.isfinite(step2).all()
    assert state.step_index == 3
    assert state.lower_order_nums == 2
    assert state.this_order == 2
    assert not np.allclose(step2, step1)
    print("scheduler checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""spsgd-lab: toy simulation of SP-SGD self-piloted sample sizes."""

from .core import (  # noqa: F401
    FiniteSum,
    Quadratic,
    Run,
    estimate_mean_fixed,
    estimate_mean_instep,
    mean,
    median,
    norm2,
    run_instep,
    run_oracle_relative,
    run_scheduled_batch,
    run_sgd,
    run_sgd_finite,
    run_sp_sgd,
    run_sp_sgd_finite,
    scalar_bias_experiment,
    tau_expected_path,
    tau_fixed_point,
    tau_simulated_path,
)

__version__ = "0.1.0"

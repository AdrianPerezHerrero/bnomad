"""Common observation/process noise prior defaults.

Dataset workflows retain their documented variance or calibrated-covariance
multiplier interpretation. Explicit recipes and fixed matrix policies override
these starting values.
"""

DEFAULT_SIGMA_PRIOR = 0.1
DEFAULT_GAMMA_PRIOR = 0.1

# Multipliers of the data-driven 'd0' bases (the runners' default --noise-base for calibrated affine arms):
# Sigma = sigma * Sigma_base and Gamma = gamma * Gamma_hat, so unlike the values above they mean the same
# in every domain. Chosen on the 2026-12 D0 screens: MIT-BIH autoencoder codes peak near (1, 0.1) and
# (10, 0.1); expression codes, whose one-step change is mostly drift inside a state, need a smaller sigma.
D0_SIGMA_PRIOR = 1.0
D0_GAMMA_PRIOR = 0.1
D0_SLOW_SIGMA_PRIOR = 0.01

# Trust-region steps allowed per Koopman emission update. Each update stops earlier once its
# rotation is stationary; on the 2026-12 motion fits no update needed more than ~120 steps.
KOOPMAN_STEPS = 200

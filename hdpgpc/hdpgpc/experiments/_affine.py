"""Shared native configuration for calibrated affine observation experiments."""
from dataclasses import replace
import numpy as np
from ..config import (HDPGPCConfig, HDPConfig, GPEmissionConfig, DynamicsConfig,
    AlignmentConfig, MatrixPolicyConfig, MultiOutputConfig,
    NoisePolicyConfig, with_mfa_emission, with_fixed_observation_model)
from ._arguments import inference_config, numerical_config, persistence_gate_options
from ._arguments import lds_update, with_noise_prior


def make_config(args, initialization, *, dynamic):
    """Shared configuration for learned MFA or fixed PCA/autoencoder emissions."""
    from sklearn.gaussian_process.kernels import RBF
    initialization = replace(initialization, Sigma=initialization.Sigma * args.sigma_prior)
    config = HDPGPCConfig(
        x_basis=np.arange(initialization.latent_dim, dtype=float)[:, None],
        verbose=args.verbose,
        emission=GPEmissionConfig(kernels=[RBF(1.)], fit_gp=False, ini_sigma=args.sigma_prior),
        dynamics=DynamicsConfig(clock=getattr(args,'dynamics_clock','cluster-clock'),
            constant_input=getattr(args, 'constant_input', False),
            constant_input_strength=getattr(args, 'constant_input_strength', 1.0),
            ini_gamma=args.gamma_prior, annealing=False,
            bayesian_params=True, free_deg_MNIV=args.lds_degrees,
            lds_update=lds_update(args), lds_scoring='final', lds_step_size=args.lds_step_size),
        alignment=AlignmentConfig(policy='none'),
        multi_output=MultiOutputConfig(use_snr=False),
        hdp=HDPConfig(hdp_hyp=args.hdp_preset, hmm_switch=args.hmm_switch,
            max_models=args.max_clusters, transition_topology=args.transition_topology,
            **persistence_gate_options(args)),
        inference=inference_config(args, schedule='offline', warp=False),
        numerics=numerical_config(args))
    if args.representation == 'mfa':
        config = with_mfa_emission(config, initialization, dynamic=dynamic,
            shared=args.shared_emission, mean_precision=args.mean_precision,
            loading_precision=args.loading_precision)
    else:
        config = with_fixed_observation_model(config, initialization,
            sigma_policy=NoisePolicyConfig(mode=args.sigma_mode))
        if not dynamic:
            config = replace(config, dynamics=replace(config.dynamics,
                A_policy=MatrixPolicyConfig(mode='fixed', value=np.zeros((initialization.latent_dim,)*2))))
    # The MFA convenience helper defaults static factors to IID assignments.
    # This experiment deliberately keeps the requested assignment process in
    # both arms: A=0/Gamma=I removes factor evolution, not HMM dependence.
    return with_noise_prior(replace(config, hdp=replace(config.hdp, hmm_switch=args.hmm_switch)), args)


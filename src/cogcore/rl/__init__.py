"""WP3: Unified RLVR / GRPO trainer jointly optimizing retrieval, latent depth, and reasoning."""

from cogcore.rl.grpo import GRPOConfig, make_frozen_reference, run_grpo_training

__all__ = ["GRPOConfig", "make_frozen_reference", "run_grpo_training"]

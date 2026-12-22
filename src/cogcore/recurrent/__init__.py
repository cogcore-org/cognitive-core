"""WP2: Post-training upcycling to Prelude -> Shared Recurrent Core -> Coda with halting gate."""

from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig
from cogcore.recurrent.tasks import WP2Example, generate_wp2_suite
from cogcore.recurrent.trainer import WP2TrainConfig, run_wp2_training

__all__ = [
    "RecurrentDepthCausalLM",
    "RecurrentDepthConfig",
    "WP2Example",
    "WP2TrainConfig",
    "generate_wp2_suite",
    "run_wp2_training",
]

"""Actor-Critic algorithms.

Math notations, derivations & scope: see ``README.md`` in this directory.
"""

from rl_gym.algorithms.actor_critic.a2c import AdvantageActorCritic
from rl_gym.algorithms.actor_critic.one_step_ac import OneStepActorCritic

__all__ = ["AdvantageActorCritic", "OneStepActorCritic"]

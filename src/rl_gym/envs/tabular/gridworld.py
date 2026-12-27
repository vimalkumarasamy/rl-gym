"""Configurable Gridworld & Sutton-Barto Dyna Maze (implements DiscreteMDPAdapter)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from rl_gym.core.protocols import TransitionModel
from rl_gym.core.registry import ENVS
from rl_gym.core.types import StepResult

# Action mapping: 0=Up, 1=Right, 2=Down, 3=Left
ACTION_DELTAS: dict[int, tuple[int, int]] = {
    0: (-1, 0),
    1: (0, 1),
    2: (1, 0),
    3: (0, -1),
}

# Classic Sutton & Barto Figure 8.2 Dyna Maze (6 rows x 9 cols)
DEFAULT_DYNA_WALLS: list[tuple[int, int]] = [
    (1, 2),
    (2, 2),
    (3, 2),
    (4, 5),
    (0, 7),
    (1, 7),
    (2, 7),
]


@ENVS.register("gridworld")
class GridworldEnvAdapter:
    """Discrete gridworld exposing both exact P(s', r | s, a) and step/reset."""

    num_envs: int = 1
    num_actions: int = 4

    def __init__(
        self,
        height: int = 4,
        width: int = 4,
        start: tuple[int, int] = (0, 0),
        goals: list[tuple[int, int]] | None = None,
        walls: list[tuple[int, int]] | None = None,
        step_reward: float = -1.0,
        goal_reward: float = 0.0,
        slip_prob: float = 0.0,
        max_steps: int = 1000,
        seed: int | None = None,
    ) -> None:
        self.height = height
        self.width = width
        self.start: tuple[int, int] = (int(start[0]), int(start[1]))
        self.goals = {tuple(g) for g in (goals if goals is not None else [(height - 1, width - 1)])}
        self.walls = {tuple(w) for w in (walls if walls is not None else [])}
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.slip_prob = slip_prob
        self.max_steps = max_steps

        self.num_states = height * width
        self.observation_space = gym.spaces.Discrete(self.num_states)
        self.action_space = gym.spaces.Discrete(self.num_actions)

        self._rng = np.random.default_rng(seed)
        self._state = self.coord_to_state(self.start)
        self._elapsed_steps = 0
        self.transitions: TransitionModel = self._build_transitions()

    def coord_to_state(self, coord: tuple[int, int]) -> int:
        r, c = coord
        return r * self.width + c

    def state_to_coord(self, state: int) -> tuple[int, int]:
        return divmod(state, self.width)

    def _move(self, coord: tuple[int, int], action: int) -> tuple[int, int]:
        dr, dc = ACTION_DELTAS[action]
        nr = max(0, min(self.height - 1, coord[0] + dr))
        nc = max(0, min(self.width - 1, coord[1] + dc))
        candidate = (nr, nc)
        return coord if candidate in self.walls else candidate

    def _build_transitions(self) -> TransitionModel:
        model: TransitionModel = {}
        for s in range(self.num_states):
            coord = self.state_to_coord(s)
            model[s] = {}
            for a in range(self.num_actions):
                if coord in self.goals or coord in self.walls:
                    model[s][a] = [(1.0, s, 0.0, coord in self.goals)]
                    continue

                if self.slip_prob <= 0.0:
                    nxt = self._move(coord, a)
                    done = nxt in self.goals
                    rew = self.goal_reward if done else self.step_reward
                    model[s][a] = [(1.0, self.coord_to_state(nxt), rew, done)]
                else:
                    # With probability slip_prob, move perpendicularly left or right.
                    perp = [(a - 1) % 4, (a + 1) % 4]
                    outcomes: list[tuple[float, int, float, bool]] = []
                    for act, prob in [
                        (a, 1.0 - self.slip_prob),
                        (perp[0], self.slip_prob / 2.0),
                        (perp[1], self.slip_prob / 2.0),
                    ]:
                        nxt = self._move(coord, act)
                        done = nxt in self.goals
                        rew = self.goal_reward if done else self.step_reward
                        outcomes.append((prob, self.coord_to_state(nxt), rew, done))
                    model[s][a] = outcomes
        return model

    def reset(self, *, seed: int | None = None) -> tuple[int, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._state = self.coord_to_state(self.start)
        self._elapsed_steps = 0
        return self._state, {"coord": self.start}

    def step(self, action: int) -> StepResult[int]:
        outcomes = self.transitions[self._state][int(action)]
        if len(outcomes) == 1:
            _, next_state, reward, terminated = outcomes[0]
        else:
            probs = [o[0] for o in outcomes]
            idx = int(self._rng.choice(len(outcomes), p=probs))
            _, next_state, reward, terminated = outcomes[idx]

        self._state = next_state
        self._elapsed_steps += 1
        truncated = (not terminated) and (self._elapsed_steps >= self.max_steps)
        return StepResult(
            obs=self._state,
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info={"coord": self.state_to_coord(self._state)},
        )

    def close(self) -> None:
        pass


@ENVS.register("dyna_maze")
class DynaMazeEnvAdapter(GridworldEnvAdapter):
    """Sutton & Barto Figure 8.2 Dyna Maze (reward +1 at goal, 0 elsewhere)."""

    def __init__(self, max_steps: int = 1000, seed: int | None = None) -> None:
        super().__init__(
            height=6,
            width=9,
            start=(2, 0),
            goals=[(0, 8)],
            walls=DEFAULT_DYNA_WALLS,
            step_reward=0.0,
            goal_reward=1.0,
            slip_prob=0.0,
            max_steps=max_steps,
            seed=seed,
        )

"""Gymnasium API adapter for the existing Pac-Man game simulation."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from actions import ALL_ACTIONS, Action
from environment import PacmanEnvironment
from state import GameState


class PacmanGymEnv(gym.Env):
    """Expose the existing game as a Gymnasium environment without changing it."""

    metadata = {"render_modes": []}

    def __init__(self, game: PacmanEnvironment):
        super().__init__()
        self.game = game
        self.state_encoder = game.state_encoder
        self.action_space = spaces.Discrete(len(ALL_ACTIONS))
        self.observation_space = spaces.Dict(
            {
                "pacman": spaces.MultiDiscrete(
                    [game.maze.width, game.maze.height], dtype=np.int64
                ),
                "chaser": spaces.MultiDiscrete(
                    [game.maze.width, game.maze.height], dtype=np.int64
                ),
                "ambusher": spaces.MultiDiscrete(
                    [game.maze.width, game.maze.height], dtype=np.int64
                ),
                "pellets": spaces.MultiBinary((game.maze.height, game.maze.width)),
            }
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError(f"Unsupported reset options: {sorted(options)}")
        state = self.game.reset(seed=seed)
        return self._observation(state), {}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action!r}")

        state, reward, terminated, info = self.game.step(Action(int(action)))
        return self._observation(state), reward, terminated, False, info

    def _observation(self, state: GameState):
        pellets = np.zeros(
            (self.game.maze.height, self.game.maze.width), dtype=np.int8
        )
        for position in self.game.maze.open_cells:
            if state.pellets & self.game.maze.bit_for(position):
                x, y = position
                pellets[y, x] = 1
        return {
            "pacman": np.asarray(state.pacman, dtype=np.int64),
            "chaser": np.asarray(state.chaser, dtype=np.int64),
            "ambusher": np.asarray(state.ambusher, dtype=np.int64),
            "pellets": pellets,
        }

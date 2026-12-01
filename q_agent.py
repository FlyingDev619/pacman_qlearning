"""Tabular Q-learning agent and single-file Q-table persistence."""
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional

from actions import Action, ALL_ACTIONS
from state import GameState, STATE_SCHEMA


class QLearningAgent:
    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 0.3,
        epsilon_min: float = 0.03,
        epsilon_decay: float = 0.9995,
        preferred_action_value: float = 20.0,
        other_initial_action_value: float = -20.0,
        prefer_route_during_exploration: float = 0.5,
        seed: Optional[int] = 67,
    ):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 <= prefer_route_during_exploration <= 1.0:
            raise ValueError("prefer_route_during_exploration must be in [0, 1]")

        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.preferred_action_value = preferred_action_value
        self.other_initial_action_value = other_initial_action_value
        self.prefer_route_during_exploration = prefer_route_during_exploration
        self.rng = random.Random(seed)
        self.q_table: Dict[str, List[float]] = {}
        self.episodes_trained = 0
        self.total_training_steps = 0
        self.win_history: List[int] = []
        self.training_history: List[dict] = []
        self.evaluation_history: List[dict] = []

    def values_for(
        self,
        state: GameState,
        preferred_action: Optional[Action] = None,
    ) -> List[float]:
        """Fetch/create a Q row, optionally initializing it with a route prior.

        The route prior is applied only once for a previously unseen state.
        After creation, all action selection is performed using Q-values.
        """
        key = state.q_key()
        values = self.q_table.get(key)
        if values is None:
            if preferred_action is None:
                values = [0.0] * len(ALL_ACTIONS)
            else:
                values = [self.other_initial_action_value] * len(ALL_ACTIONS)
                values[int(preferred_action)] = self.preferred_action_value
            self.q_table[key] = values
        return values

    def choose_action(
        self,
        state: GameState,
        explore: bool = True,
        preferred_action: Optional[Action] = None,
    ) -> Action:
        values = self.values_for(state, preferred_action)

        if explore and self.rng.random() < self.epsilon:
            if (
                preferred_action is not None
                and self.rng.random() < self.prefer_route_during_exploration
            ):
                return preferred_action
            return self.rng.choice(ALL_ACTIONS)

        best_value = max(values)
        best_indices = [i for i, value in enumerate(values) if value == best_value]
        if explore:
            return Action(self.rng.choice(best_indices))
        # Deterministic greedy action for repeatable evaluation/playback.
        return Action(best_indices[0])

    def greedy_action(
        self,
        state: GameState,
        preferred_action: Optional[Action] = None,
    ) -> Action:
        """Use the greedy Q action, or the route prior for an unseen state."""
        values = self.q_table.get(state.q_key())
        if values is None:
            if preferred_action is None:
                return Action.UP
            return preferred_action
        return Action(max(range(len(values)), key=values.__getitem__))

    def learn(
        self,
        state: GameState,
        action: Action,
        reward: float,
        next_state: GameState,
        terminal: bool,
        next_preferred_action: Optional[Action] = None,
    ) -> None:
        current_values = self.values_for(state)
        action_index = int(action)
        old_value = current_values[action_index]
        future_value = (
            0.0
            if terminal
            else max(self.values_for(next_state, next_preferred_action))
        )
        target = reward + self.gamma * future_value
        current_values[action_index] = old_value + self.alpha * (target - old_value)

    def finish_episode(self, won: bool) -> None:
        self.episodes_trained += 1
        self.win_history.append(1 if won else 0)
        self.win_history = self.win_history[-100:]
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    @property
    def recent_win_rate(self) -> float:
        if not self.win_history:
            return 0.0
        return sum(self.win_history) / len(self.win_history)

    def save(self, path: str | Path, maze_signature: str) -> None:
        """Atomically overwrite one JSON file containing table and results."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 4,
            "state_schema": STATE_SCHEMA,
            "maze_signature": maze_signature,
            "action_order": [action.name for action in ALL_ACTIONS],
            "metadata": {
                "episodes_trained": self.episodes_trained,
                "total_training_steps": self.total_training_steps,
                "alpha": self.alpha,
                "gamma": self.gamma,
                "epsilon": self.epsilon,
                "epsilon_min": self.epsilon_min,
                "epsilon_decay": self.epsilon_decay,
                "preferred_action_value": self.preferred_action_value,
                "other_initial_action_value": self.other_initial_action_value,
                "prefer_route_during_exploration": self.prefer_route_during_exploration,
                "recent_win_rate": self.recent_win_rate,
                "win_history_last_100": self.win_history,
                "training_history": self.training_history,
                "evaluation_history": self.evaluation_history,
            },
            "q_table": self.q_table,
        }
        temporary = target.with_suffix(target.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(payload, file, separators=(",", ":"))
        os.replace(temporary, target)

    @classmethod
    def load(
        cls,
        path: str | Path,
        expected_maze_signature: str,
        seed: Optional[int] = 67,
        allow_maze_mismatch: bool = False,
    ) -> "QLearningAgent":
        """Load a compatible Q-table, optionally allowing a different maze."""
        source = Path(path)
        with source.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if payload.get("format_version") != 4 or payload.get("state_schema") != STATE_SCHEMA:
            raise ValueError(
                "Saved Q-table uses an older or incompatible state representation; "
                "start a fresh training run with --fresh."
            )
        if (
            payload.get("maze_signature") != expected_maze_signature
            and not allow_maze_mismatch
        ):
            raise ValueError("Saved Q-table belongs to a different maze layout")
        if payload.get("action_order") != [action.name for action in ALL_ACTIONS]:
            raise ValueError("Saved Q-table action order does not match this project")

        metadata = payload.get("metadata", {})
        agent = cls(
            alpha=float(metadata.get("alpha", 0.1)),
            gamma=float(metadata.get("gamma", 0.99)),
            epsilon=float(metadata.get("epsilon", 0.03)),
            epsilon_min=float(metadata.get("epsilon_min", 0.03)),
            epsilon_decay=float(metadata.get("epsilon_decay", 0.9995)),
            preferred_action_value=float(metadata.get("preferred_action_value", 20.0)),
            other_initial_action_value=float(metadata.get("other_initial_action_value", -20.0)),
            prefer_route_during_exploration=float(
                metadata.get("prefer_route_during_exploration", 0.5)
            ),
            seed=seed,
        )
        agent.episodes_trained = int(metadata.get("episodes_trained", 0))
        agent.total_training_steps = int(metadata.get("total_training_steps", 0))
        agent.win_history = [
            int(value) for value in metadata.get("win_history_last_100", [])
        ][-100:]
        agent.training_history = list(metadata.get("training_history", []))
        agent.evaluation_history = list(metadata.get("evaluation_history", []))
        agent.q_table = {
            str(key): [float(value) for value in values]
            for key, values in payload.get("q_table", {}).items()
        }
        return agent

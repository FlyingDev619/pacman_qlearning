"""Fast, headless, route-guided tabular Q-learning and evaluation."""
from pathlib import Path
from typing import Optional

import gymnasium

from config import LearningSettings
from environment import PacmanEnvironment
from gym_environment import PacmanGymEnv
from planner import SafePelletPlanner
from q_agent import QLearningAgent


class Trainer:
    def __init__(
        self,
        environment: PacmanEnvironment,
        agent: QLearningAgent,
        save_path: str | Path,
        settings: Optional[LearningSettings] = None,
        planner: Optional[SafePelletPlanner] = None,
    ):
        self.environment = environment
        self.agent = agent
        self.save_path = Path(save_path)
        self.settings = settings or LearningSettings()
        self.gym_environment = gymnasium.wrappers.TimeLimit(
            PacmanGymEnv(environment),
            max_episode_steps=self.settings.max_steps_per_episode,
        )
        self.planner = planner or SafePelletPlanner(environment.maze, ghost_settings=environment.settings.ghosts)

    @staticmethod
    def _state_potential(state) -> float:
        # The requested reward function is used without additional shaping.
        return 0.0

    def train(self, episodes: int) -> QLearningAgent:
        if episodes <= 0:
            raise ValueError("episodes must be greater than zero")

        block_wins = 0
        block_rewards = 0.0
        block_episodes = 0
        steps_this_run = 0

        for _ in range(episodes):
            # Fixed per-episode seeds make runs reproducible while still giving
            # each episode a different ghost random sequence.
            episode_seed = 10_000 + self.agent.episodes_trained
            observation, _ = self.gym_environment.reset(seed=episode_seed)
            state = self.environment.state_encoder.from_observation(observation)
            episode_reward = 0.0
            won = False
            episode_steps = 0

            for _ in range(self.settings.max_steps_per_episode):
                route_prior = self.planner.choose_action(state)
                action = self.agent.choose_action(
                    state,
                    explore=True,
                    preferred_action=route_prior,
                )
                next_observation, reward, terminated, truncated, info = (
                    self.gym_environment.step(int(action))
                )
                next_state = self.environment.state_encoder.from_observation(next_observation)
                episode_steps += 1
                episode_reward += reward
                steps_this_run += 1
                self.agent.total_training_steps += 1

                terminal = terminated or truncated
                next_prior = (
                    None if terminal else self.planner.choose_action(next_state)
                )
                next_potential = 0.0 if terminal else self._state_potential(next_state)
                shaping = self.settings.potential_shaping_weight * (
                    self.agent.gamma * next_potential - self._state_potential(state)
                )
                self.agent.learn(
                    state,
                    action,
                    reward + shaping,
                    next_state,
                    terminal=terminal,
                    next_preferred_action=next_prior,
                )
                state = next_state

                if self.agent.total_training_steps % self.settings.log_every_steps == 0:
                    print(
                        f"[step {self.agent.total_training_steps:,}] "
                        f"episode={self.agent.episodes_trained + 1:,} "
                        f"episode_step={episode_steps:,} "
                        f"reward={episode_reward:.1f} "
                        f"pellets_left={info['remaining_pellets']} "
                        f"epsilon={self.agent.epsilon:.4f}",
                        flush=True,
                    )
                if terminal:
                    won = bool(info["won"]) if terminated else False
                    break

            self.agent.finish_episode(won)
            block_episodes += 1
            block_wins += int(won)
            block_rewards += episode_reward

            if self.agent.episodes_trained % 100 == 0:
                print(
                    f"[episode {self.agent.episodes_trained:,}] "
                    f"recent_win_rate={self.agent.recent_win_rate:.1%} "
                    f"episode_reward={episode_reward:.1f} "
                    f"steps={episode_steps:,} "
                    f"q_states={len(self.agent.q_table):,}",
                    flush=True,
                )

            if self.agent.episodes_trained % self.settings.save_every_episodes == 0:
                self._finish_save_block(block_episodes, block_wins, block_rewards)
                block_episodes = 0
                block_wins = 0
                block_rewards = 0.0
                self.agent.save(
                    self.save_path, self.environment.maze.signature()
                )
                print(
                    f"Saved one Q-table file: {self.save_path} "
                    f"(episodes={self.agent.episodes_trained:,}, "
                    f"states={len(self.agent.q_table):,})",
                    flush=True,
                )

        if block_episodes:
            self._finish_save_block(block_episodes, block_wins, block_rewards)
        self.agent.save(self.save_path, self.environment.maze.signature())
        print(
            "Training finished. "
            f"episodes={self.agent.episodes_trained:,}, "
            f"recent_win_rate={self.agent.recent_win_rate:.1%}, "
            f"q_states={len(self.agent.q_table):,}, "
            f"steps_this_run={steps_this_run:,}",
            flush=True,
        )
        return self.agent

    def _finish_save_block(self, episodes: int, wins: int, reward_sum: float) -> None:
        if episodes <= 0:
            return
        self.agent.training_history.append(
            {
                "through_episode": self.agent.episodes_trained,
                "episodes_in_block": episodes,
                "wins": wins,
                "win_rate": wins / episodes,
                "average_reward": reward_sum / episodes,
            }
        )

    def evaluate(self, episodes: int = 300, seed: int = 90_000) -> dict:
        """Evaluate greedy Q-table decisions on independent deterministic games.

        Known observations use their greedy Q-table row. An unseen observation
        uses the route prior, without inserting a row or updating Q-values.
        """
        if episodes <= 0:
            raise ValueError("evaluation episodes must be greater than zero")

        evaluation_game = PacmanEnvironment(
            self.environment.maze,
            self.environment.settings,
            seed=seed,
        )
        evaluation_environment = gymnasium.wrappers.TimeLimit(
            PacmanGymEnv(evaluation_game),
            max_episode_steps=self.settings.max_steps_per_episode,
        )
        wins = 0
        total_steps = 0
        total_remaining = 0

        for episode_index in range(episodes):
            observation, _ = evaluation_environment.reset(seed=seed + episode_index)
            state = evaluation_game.state_encoder.from_observation(observation)
            info = {"won": False, "remaining_pellets": state.remaining_pellets, "steps": 0}

            for _ in range(self.settings.max_steps_per_episode):
                route_prior = self.planner.choose_action(state)
                action = self.agent.greedy_action(
                    state,
                    preferred_action=route_prior,
                )
                observation, _, terminated, truncated, info = (
                    evaluation_environment.step(int(action))
                )
                state = evaluation_game.state_encoder.from_observation(observation)
                if terminated or truncated:
                    break

            wins += int(bool(info["won"]))
            total_steps += int(info["steps"])
            total_remaining += int(info["remaining_pellets"])

        result = {
            "episodes_trained": self.agent.episodes_trained,
            "evaluation_episodes": episodes,
            "wins": wins,
            "win_rate": wins / episodes,
            "average_steps": total_steps / episodes,
            "average_pellets_remaining": total_remaining / episodes,
            "seed": seed,
        }
        self.agent.evaluation_history.append(result)
        self.agent.save(self.save_path, self.environment.maze.signature())
        return result

    def train_until_target(
        self,
        target_win_rate: float = 0.80,
        evaluation_episodes: int = 300,
        evaluate_every: int = 300,
        max_total_episodes: int = 100_000,
        evaluation_seed: int = 90_000,
    ) -> QLearningAgent:
        """Continue tabular training until held-out greedy evaluation meets target."""
        if not 0.0 < target_win_rate <= 1.0:
            raise ValueError("target_win_rate must be in (0, 1]")
        if evaluate_every <= 0 or max_total_episodes <= 0:
            raise ValueError("evaluate_every and max_total_episodes must be positive")

        starting_episode = self.agent.episodes_trained
        evaluation_round = 0
        print(
            f"Training target: evaluation win rate >= {target_win_rate:.1%}; "
            f"evaluation games={evaluation_episodes}; "
            f"episode budget={max_total_episodes:,}.",
            flush=True,
        )

        while self.agent.episodes_trained - starting_episode < max_total_episodes:
            trained = self.agent.episodes_trained - starting_episode
            chunk = min(evaluate_every, max_total_episodes - trained)
            self.train(chunk)
            evaluation_round += 1
            result = self.evaluate(
                episodes=evaluation_episodes,
                seed=evaluation_seed + (evaluation_round - 1) * evaluation_episodes,
            )
            print(
                f"[evaluation after episode {self.agent.episodes_trained:,}] "
                f"win_rate={result['win_rate']:.1%} "
                f"({result['wins']}/{result['evaluation_episodes']}), "
                f"average_steps={result['average_steps']:.1f}, "
                f"average_pellets_remaining={result['average_pellets_remaining']:.1f}",
                flush=True,
            )
            if result["win_rate"] >= target_win_rate:
                print("Target reached. Q-table saved.", flush=True)
                return self.agent

        last_rate = (
            self.agent.evaluation_history[-1]["win_rate"]
            if self.agent.evaluation_history
            else 0.0
        )
        print(
            f"Episode budget reached before target. "
            f"latest evaluation win rate={last_rate:.1%}. "
            f"Q-table saved at {self.save_path}.",
            flush=True,
        )
        return self.agent

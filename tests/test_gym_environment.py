import tempfile
import unittest
from pathlib import Path

import gymnasium

from actions import Action
from config import GameSettings, MAZE_ROWS
from gym_environment import PacmanGymEnv
from maze import Maze
from q_agent import QLearningAgent


class PacmanGymEnvironmentTests(unittest.TestCase):
    def make_game(self, seed):
        return PacmanGymEnv(Maze(MAZE_ROWS), GameSettings(), seed=seed)

    def test_reset_and_step_follow_gymnasium_api(self):
        env = self.make_game(seed=123)
        observation, info = env.reset(seed=123)
        self.assertEqual(info, {})
        self.assertTrue(env.observation_space.contains(observation))
        self.assertEqual(env.state.pacman, (1, 1))
        self.assertEqual(env.state.nearest_pellet_direction, Action.DOWN)

        observation, reward, terminated, truncated, info = env.step(int(Action.RIGHT))

        self.assertEqual(env.state.pacman, (2, 1))
        self.assertTrue(env.observation_space.contains(observation))
        self.assertEqual(reward, 9.0)
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info["pellet_eaten"])

    def test_time_limit_reports_truncation(self):
        env = gymnasium.wrappers.TimeLimit(
            self.make_game(seed=7),
            max_episode_steps=1,
        )
        env.reset(seed=7)

        _, _, terminated, truncated, _ = env.step(int(Action.UP))

        self.assertFalse(terminated)
        self.assertTrue(truncated)

    def test_greedy_ties_still_choose_the_first_action(self):
        env = self.make_game(seed=7)
        agent = QLearningAgent()
        agent.q_table[env.state.q_key()] = [1.0, 3.0, 3.0, 0.0]

        self.assertEqual(agent.greedy_action(env.state), Action.DOWN)

    def test_q_table_can_be_loaded_for_a_different_maze_when_allowed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "q_table.json"
            original = QLearningAgent()
            original.save(path, maze_signature="original-maze")

            with self.assertRaisesRegex(ValueError, "different maze layout"):
                QLearningAgent.load(path, expected_maze_signature="new-maze")

            loaded = QLearningAgent.load(
                path,
                expected_maze_signature="new-maze",
                allow_maze_mismatch=True,
            )

        self.assertEqual(loaded.q_table, original.q_table)


if __name__ == "__main__":
    unittest.main()

import unittest

import gymnasium

from actions import Action
from config import GameSettings, MAZE_ROWS
from environment import PacmanEnvironment
from gym_environment import PacmanGymEnv
from maze import Maze


class PacmanGymEnvironmentTests(unittest.TestCase):
    def make_game(self, seed):
        return PacmanEnvironment(Maze(MAZE_ROWS), GameSettings(), seed=seed)

    def test_observations_and_transitions_match_the_existing_game(self):
        game = self.make_game(seed=10)
        reference = self.make_game(seed=123)
        env = PacmanGymEnv(game)

        observation, info = env.reset(seed=123)
        self.assertEqual(info, {})
        self.assertTrue(env.observation_space.contains(observation))
        self.assertEqual(
            game.state_encoder.from_observation(observation),
            game.state,
        )

        for action in (Action.RIGHT, Action.DOWN, Action.LEFT, Action.UP):
            observation, reward, terminated, truncated, info = env.step(int(action))
            expected_state, expected_reward, expected_done, expected_info = (
                reference.step(action)
            )
            self.assertEqual(
                game.state_encoder.from_observation(observation),
                expected_state,
            )
            self.assertEqual(reward, expected_reward)
            self.assertEqual(terminated, expected_done)
            self.assertFalse(truncated)
            self.assertEqual(info, expected_info)
            if terminated:
                break

    def test_time_limit_reports_truncation(self):
        env = gymnasium.wrappers.TimeLimit(
            PacmanGymEnv(self.make_game(seed=7)),
            max_episode_steps=1,
        )
        env.reset(seed=7)

        _, _, terminated, truncated, _ = env.step(int(Action.UP))

        self.assertFalse(terminated)
        self.assertTrue(truncated)


if __name__ == "__main__":
    unittest.main()

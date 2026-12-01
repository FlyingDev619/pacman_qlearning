"""Entry point: `python main.py train` or `python main.py play`."""
import argparse
from pathlib import Path

from config import GameSettings, LearningSettings, MAZE_ROWS, Q_TABLE_PATH
from environment import PacmanEnvironment
from maze import Maze
from q_agent import QLearningAgent
from trainer import Trainer

PROJECT_DIR = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pac-Man with tabular Q-learning")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    train_parser = subparsers.add_parser("train", help="Run fast, headless Q-learning")
    train_parser.add_argument("--episodes", type=int, default=300)
    train_parser.add_argument("--alpha", type=float, default=None)
    train_parser.add_argument("--gamma", type=float, default=None)
    train_parser.add_argument("--epsilon", type=float, default=None)
    train_parser.add_argument("--max-steps", type=int, default=1500)
    train_parser.add_argument("--seed", type=int, default=67)
    train_parser.add_argument("--fresh", action="store_true", help="Ignore any saved Q-table")
    train_parser.add_argument("--resume", action="store_true", help="Resume saved Q-table (default)")
    train_parser.add_argument(
        "--target-win-rate",
        type=float,
        default=None,
        help="Train until independent greedy evaluation reaches this rate, e.g. 0.80",
    )
    train_parser.add_argument("--eval-episodes", type=int, default=300)
    train_parser.add_argument("--eval-every", type=int, default=300)
    train_parser.add_argument("--max-total-episodes", type=int, default=100_000)

    play_parser = subparsers.add_parser("play", help="Open the Pygame play interface")
    play_parser.add_argument("--seed", type=int, default=None)
    return parser


def run_training(args) -> None:
    maze = Maze(MAZE_ROWS)
    game_settings = GameSettings()
    environment = PacmanEnvironment(maze, game_settings, seed=args.seed)
    save_path = PROJECT_DIR / Q_TABLE_PATH
    defaults = LearningSettings()

    if args.fresh or not save_path.exists():
        alpha = defaults.alpha if args.alpha is None else args.alpha
        gamma = defaults.gamma if args.gamma is None else args.gamma
        epsilon = defaults.epsilon if args.epsilon is None else args.epsilon
        agent = QLearningAgent(
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            preferred_action_value=defaults.preferred_action_value,
            other_initial_action_value=defaults.other_initial_action_value,
            prefer_route_during_exploration=defaults.prefer_route_during_exploration,
            seed=args.seed,
        )
        print("Starting a fresh Q-table.", flush=True)
    else:
        agent = QLearningAgent.load(save_path, maze.signature(), seed=args.seed)
        alpha = agent.alpha if args.alpha is None else args.alpha
        gamma = agent.gamma if args.gamma is None else args.gamma
        epsilon = agent.epsilon if args.epsilon is None else args.epsilon
        agent.alpha = alpha
        agent.gamma = gamma
        agent.epsilon = epsilon
        print(
            f"Resuming Q-table: episodes={agent.episodes_trained:,}, "
            f"states={len(agent.q_table):,}, epsilon={agent.epsilon:.4f}, "
            f"alpha={agent.alpha:.3f}, gamma={agent.gamma:.3f}",
            flush=True,
        )

    learning_settings = LearningSettings(
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        max_steps_per_episode=args.max_steps,
    )
    trainer = Trainer(environment, agent, save_path, learning_settings)
    if args.target_win_rate is not None:
        trainer.train_until_target(
            target_win_rate=args.target_win_rate,
            evaluation_episodes=args.eval_episodes,
            evaluate_every=args.eval_every,
            max_total_episodes=args.max_total_episodes,
        )
    else:
        trainer.train(args.episodes)


def run_play(args) -> None:
    # Import Pygame only for play mode. Headless training has no UI dependency.
    from ui import PacmanUI

    maze = Maze(MAZE_ROWS)
    ui = PacmanUI(maze, GameSettings())
    if args.seed is not None:
        ui.environment.reset(seed=args.seed)
    ui.run()


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "train":
        run_training(args)
    elif args.mode == "play":
        run_play(args)


if __name__ == "__main__":
    main()

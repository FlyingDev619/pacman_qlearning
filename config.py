"""Project configuration. Most gameplay and learning settings live here."""
from dataclasses import dataclass
from typing import Tuple


MAZE_ROWS = (
    "###############",
    "#.............#",
    "#.###.###.###.#",
    "#.........#...#",
    "#.#.#.###.#.#.#",
    "#.......#.....#",
    "#.###.#...###.#",
    "#.......#.....#",
    "#.###.#.#.#.#.#",
    "#.............#",
    "#.#.#.###.#.###",
    "#.............#",
    "#.###.###.###.#",
    "#.............#",
    "###############",
)


@dataclass(frozen=True)
class RewardSettings:
    pellet: float = 10.0
    win: float = 500.0
    caught: float = -300.0
    wall: float = -5.0
    step: float = -1.0


@dataclass(frozen=True)
class GhostSettings:
    chaser_rate: float = 0.7
    ambusher_rate: float = 0.6
    # EACH ghost independently receives 2 movement turns per 3 Pac-Man turns
    # (66.67% of Pac-Man's movement rate).
    speed_numerator: int = 2
    speed_denominator: int = 3
    ambush_lookahead: int = 2

    def __post_init__(self) -> None:
        if self.speed_denominator <= 0:
            raise ValueError("speed_denominator must be positive")
        if not 0 < self.speed_numerator <= self.speed_denominator:
            raise ValueError("speed_numerator must be between 1 and speed_denominator")


@dataclass(frozen=True)
class GameSettings:
    pacman_start: Tuple[int, int] = (1, 1)
    chaser_start: Tuple[int, int] = (13, 13)
    ambusher_start: Tuple[int, int] = (13, 1)
    rewards: RewardSettings = RewardSettings()
    ghosts: GhostSettings = GhostSettings()


@dataclass(frozen=True)
class LearningSettings:
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon: float = 0.3
    epsilon_min: float = 0.03
    epsilon_decay: float = 0.9995
    max_steps_per_episode: int = 1500
    save_every_episodes: int = 500
    log_every_steps: int = 1000
    preferred_action_value: float = 20.0
    other_initial_action_value: float = -20.0
    prefer_route_during_exploration: float = 0.5
    potential_shaping_weight: float = 0.0


WINDOW_WIDTH = 1180
WINDOW_HEIGHT = 780
CELL_SIZE = 40
BOARD_X = 32
BOARD_Y = 112
Q_TABLE_PATH = "data/q_table.json"

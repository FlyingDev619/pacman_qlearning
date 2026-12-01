# Pac-Man Tabular Q-Learning

## Q-learning state (schema v7)

The Q-table key contains only the requested observation:
- Pac-Man's exact grid position
- Chaser's exact grid position
- Ambusher's exact grid position
- A 4x4 local cell-status view (wall, pellet, chaser, ambusher bit flags)
- Direction to the nearest remaining pellet, found with maze-aware BFS

A 4x4 view cannot be perfectly symmetric around one cell. The implementation uses offsets `-1, 0, 1, 2` on each axis, placing Pac-Man in one of the four central cells. The complete pellet bitmask remains available to the environment and route planner, but is not part of the Q-table key. The state does not include previous action, ghost movement phase/timing, ghost direction/bearing, ghost-distance bands, pellet-distance bands, global pellet masks, or progress bands.

The environment still tracks previous action and ghost movement clocks internally because they are required to simulate ambusher behavior and movement. They are not features in `GameState.q_key()`.

## Rewards

| Event | Reward |
|---|---:|
| Eat pellet | +10 |
| Win | +500 |
| Get caught | -300 |
| Hit wall | -5 |
| Normal move | -1 |

Wall penalty replaces the normal movement penalty; they are not added together. Extra potential-based reward shaping is disabled.

## Gymnasium interface

Training uses Gymnasium's environment API through `PacmanGymEnv`. Its action
space is `Discrete(4)` (the existing UP, DOWN, LEFT, RIGHT order), and its
observation is a `Dict` containing Pac-Man and ghost coordinates plus the pellet
grid. Rewards remain the values defined above, and Gymnasium reports terminal
games separately from time-limit truncations.

The tabular `QLearningAgent` remains project code because Gymnasium provides the
environment interface, not a Q-learning policy. The trainer converts Gymnasium
observations into the existing `GameState`, preserving the Q-table keys and
learning updates. The Pygame play interface continues using the same game
simulation.

Install dependencies with `pip install -r requirements.txt`. To use the
Gymnasium API directly:

```python
from config import GameSettings, MAZE_ROWS
from environment import PacmanEnvironment
from gym_environment import PacmanGymEnv
from maze import Maze

game = PacmanEnvironment(Maze(MAZE_ROWS), GameSettings())
env = PacmanGymEnv(game)
observation, info = env.reset(seed=7)
observation, reward, terminated, truncated, info = env.step(3)  # RIGHT
env.close()
```

## Ghost speed

Each ghost independently moves at 2/3 (66.67%, approximately 66%) of Pac-Man's movement rate: two ghost movement events for every three Pac-Man turns on average. Their movement clocks are staggered.

## Training

This project uses tabular Q-learning, not DQN. Training is headless and does not require Pygame.

```bash
python main.py train --fresh --target-win-rate 0.85 --eval-episodes 300 --eval-every 500 --max-total-episodes 100000
```

Resume from the saved Q-table:

```bash
python main.py train --resume --target-win-rate 0.85 --eval-episodes 300 --eval-every 500 --max-total-episodes 100000
```

The target is considered reached only when a separate greedy evaluation wins at least 85% of 300 games. Checkpoints are saved to `data/q_table.json`.

## Current checkpoint

The included Q-table uses schema v7 and contains 10,800 completed training episodes and 1,085,007 states. The latest independent greedy evaluation (300 games, seed 90,000) was 215 wins / 300 = 71.67%. The requested 85% target was not reached despite continued training; do not treat the training win rate as the evaluation win rate. The restricted observation omits global pellet layout and ghost timing, so different underlying situations can share one Q-table key, limiting tabular learning.

## Play

```bash
python main.py play
```

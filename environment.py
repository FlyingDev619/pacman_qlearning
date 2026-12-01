"""Headless Pac-Man environment. It has no dependency on Pygame."""
import random
from typing import Dict, Optional, Tuple

from actions import Action, ALL_ACTIONS
from config import GameSettings
from ghosts import AmbusherGhost, ChaserGhost
from maze import Maze
from rewards import RewardModel
from state import GameState, StateEncoder


class PacmanEnvironment:
    """One Pac-Man action is one time step.

    Each ghost has its own movement accumulator. At the default 2/3 rate,
    each ghost receives exactly 2 movement turns per 3 Pac-Man turns. The
    two clocks are staggered so the ghosts do not always move simultaneously.
    """

    def __init__(
        self,
        maze: Maze,
        settings: Optional[GameSettings] = None,
        seed: Optional[int] = None,
    ):
        self.maze = maze
        self.settings = settings or GameSettings()
        self.reward_model = RewardModel(self.settings.rewards)
        self.rng = random.Random(seed)
        self.action_space = ALL_ACTIONS
        self.state_encoder = StateEncoder(maze, view_size=4)
        self._validate_spawns()
        self.state: GameState
        self.done = False
        self.won = False
        self.score = 0.0
        self.steps = 0
        self.reset()

    def _validate_spawns(self) -> None:
        spawns = (
            self.settings.pacman_start,
            self.settings.chaser_start,
            self.settings.ambusher_start,
        )
        if len(set(spawns)) != len(spawns):
            raise ValueError("Pac-Man and both ghosts must have different starting cells")
        for spawn in spawns:
            if not self.maze.is_open(spawn):
                raise ValueError(f"Spawn position {spawn} is not an open maze cell")
        if not self.maze.connected():
            raise ValueError("Maze has disconnected walkable areas; check the maze layout")

    def reset(self, seed: Optional[int] = None) -> GameState:
        if seed is not None:
            self.rng.seed(seed)
        cfg = self.settings
        pellet_mask = self.maze.pellet_mask()
        # Pac-Man eats the pellet under his starting position at reset.
        pellet_mask &= ~self.maze.bit_for(cfg.pacman_start)
        self.previous_action = None
        self.ghost_phase = (0, 1)
        self.state = self._encode_state(
            cfg.pacman_start,
            cfg.chaser_start,
            cfg.ambusher_start,
            pellet_mask,
        )
        self.chaser = ChaserGhost("Chaser", cfg.chaser_start, cfg.ghosts.chaser_rate)
        self.ambusher = AmbusherGhost("Ambusher", cfg.ambusher_start, cfg.ghosts.ambusher_rate)
        self.ambusher.lookahead = cfg.ghosts.ambush_lookahead
        self.done = False
        self.won = False
        self.score = 0.0
        self.steps = 0
        # Counts scheduled movement turns (not necessarily net displacement).
        self.ghost_move_events = {"chaser": 0, "ambusher": 0}
        return self.state

    def _encode_state(
        self,
        pacman,
        chaser,
        ambusher,
        pellets,
    ) -> GameState:
        return self.state_encoder.encode(
            pacman=pacman,
            chaser=chaser,
            ambusher=ambusher,
            pellets=pellets,
        )

    def step(self, action: Action) -> Tuple[GameState, float, bool, Dict[str, object]]:
        if self.done:
            raise RuntimeError("Episode is finished. Call reset() before step().")
        if not isinstance(action, Action):
            action = Action(action)

        cfg = self.settings
        old = self.state
        self.steps += 1

        moved_to = self.maze.move(old.pacman, action)
        moved = moved_to is not None
        pacman = moved_to if moved else old.pacman
        reward = self.reward_model.movement_reward(moved)

        # Collision on Pac-Man's move is checked before collecting a pellet.
        if pacman == old.chaser or pacman == old.ambusher:
            reward += self.reward_model.caught_reward()
            self.done = True
            self.won = False
            self.previous_action = action if moved else self.previous_action
            self.state = self._encode_state(
                pacman, old.chaser, old.ambusher, old.pellets,
            )
            self.score += reward
            return self.state, reward, self.done, self._info(False, True, False, moved)

        pellet_mask = old.pellets
        pellet_eaten = bool(pellet_mask & self.maze.bit_for(pacman))
        if pellet_eaten:
            pellet_mask &= ~self.maze.bit_for(pacman)
            reward += self.reward_model.pellet_reward()

        previous_action = action if moved else self.previous_action
        chaser_phase, ambusher_phase = self.ghost_phase
        chaser_position = old.chaser
        ambusher_position = old.ambusher

        # Winning happens as soon as the final pellet is eaten.
        if pellet_mask == 0:
            reward += self.reward_model.win_reward()
            self.done = True
            self.won = True
        else:
            # Advance each ghost's clock independently. With 2/3, each
            # ghost moves on 2 of every 3 Pac-Man actions (66.67%).
            chaser_phase, chaser_moves = self._advance_ghost_clock(chaser_phase)
            ambusher_phase, ambusher_moves = self._advance_ghost_clock(ambusher_phase)

            if chaser_moves:
                self.ghost_move_events["chaser"] += 1
                self.chaser.position = old.chaser
                chaser_position = self.chaser.next_position(
                    self.maze, pacman, previous_action, self.rng
                )
                self.chaser.position = chaser_position

            if ambusher_moves:
                self.ghost_move_events["ambusher"] += 1
                self.ambusher.position = old.ambusher
                ambusher_position = self.ambusher.next_position(
                    self.maze, pacman, previous_action, self.rng
                )
                self.ambusher.position = ambusher_position

            if pacman == chaser_position or pacman == ambusher_position:
                reward += self.reward_model.caught_reward()
                self.done = True
                self.won = False

        self.previous_action = previous_action
        self.ghost_phase = (chaser_phase, ambusher_phase)
        self.state = self._encode_state(
            pacman,
            chaser_position,
            ambusher_position,
            pellet_mask,
        )
        self.score += reward
        info = self._info(pellet_eaten, self.done and not self.won, self.won, moved)
        return self.state, reward, self.done, info

    def _advance_ghost_clock(self, phase: int) -> Tuple[int, bool]:
        """Advance one ghost's exact rational movement clock by one Pac-Man turn."""
        ghosts = self.settings.ghosts
        phase += ghosts.speed_numerator
        if phase >= ghosts.speed_denominator:
            return phase - ghosts.speed_denominator, True
        return phase, False

    def _info(self, pellet_eaten: bool, caught: bool, won: bool, moved: bool) -> Dict[str, object]:
        return {
            "pellet_eaten": pellet_eaten,
            "remaining_pellets": self.state.remaining_pellets,
            "caught": caught,
            "won": won,
            "moved": moved,
            "steps": self.steps,
            "score": self.score,
            "ghost_move_events": dict(self.ghost_move_events),
        }

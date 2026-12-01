"""Ghost policies are deliberately separate so they are easy to modify."""
from dataclasses import dataclass
from state import Position


@dataclass
class Ghost:
    name: str
    position: Position
    behavior_rate: float


class ChaserGhost(Ghost):
    """Chases Pac-Man with behavior_rate probability; otherwise wanders."""

    def next_position(self, maze, pacman, previous_action, rng) -> Position:
        del previous_action
        legal = maze.neighbors(self.position)
        if not legal:
            return self.position
        if rng.random() < self.behavior_rate:
            return maze.shortest_next_step(self.position, pacman, rng)
        return rng.choice(legal)


class AmbusherGhost(Ghost):
    """Targets two cells ahead with behavior_rate probability; otherwise wanders."""

    lookahead: int = 2

    def next_position(self, maze, pacman, previous_action, rng) -> Position:
        legal = maze.neighbors(self.position)
        if not legal:
            return self.position
        if rng.random() < self.behavior_rate:
            target = maze.forward_target(pacman, previous_action, self.lookahead)
            return maze.shortest_next_step(self.position, target, rng)
        # The non-ambush branch is genuinely random movement, not direct pursuit.
        return rng.choice(legal)

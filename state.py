"""Compact tabular state encoder for the requested Pac-Man observation."""
from collections import deque
from dataclasses import dataclass
from enum import IntFlag
from typing import Optional, Tuple

from actions import ACTION_DELTAS, Action

Position = Tuple[int, int]
STATE_SCHEMA = "pacman-chaser-ambusher-positions_4x4-cell-status_nearest-pellet-direction_v7"


class CellStatus(IntFlag):
    WALL = 1
    PELLET = 2
    CHASER = 4
    AMBUSHER = 8


@dataclass(frozen=True, slots=True)
class GameState:
    # These are the only global positional features in the Q-learning state.
    pacman: Position
    chaser: Position
    ambusher: Position
    local_view: Tuple[int, ...]
    nearest_pellet_direction: Optional[Action]
    # Retained as environment data for pellet collection/planning, but excluded
    # from q_key so the complete pellet map is not an extra state feature.
    pellets: int

    @property
    def remaining_pellets(self) -> int:
        return self.pellets.bit_count()

    def q_key(self) -> str:
        local = ",".join(str(status) for status in self.local_view)
        nearest = -1 if self.nearest_pellet_direction is None else int(self.nearest_pellet_direction)
        return (
            f"P{self.pacman[0]},{self.pacman[1]}"
            f"|C{self.chaser[0]},{self.chaser[1]}"
            f"|A{self.ambusher[0]},{self.ambusher[1]}"
            f"|L{local}|N{nearest}"
        )


class StateEncoder:
    """Encode positions, a 4x4 local cell view, and nearest-pellet direction."""

    # A 4x4 grid cannot be perfectly symmetric around one cell. This convention
    # places Pac-Man in the upper-left of the four central cells (index 5).
    OFFSETS = (-1, 0, 1, 2)

    def __init__(self, maze, view_size: int = 4):
        if view_size != 4:
            raise ValueError("The requested observation uses a 4x4 local view")
        self.maze = maze

    def local_view(self, pacman, chaser, ambusher, pellets):
        result = []
        for dy in self.OFFSETS:
            for dx in self.OFFSETS:
                pos = (pacman[0] + dx, pacman[1] + dy)
                status = CellStatus(0)
                if not self.maze.is_open(pos):
                    status |= CellStatus.WALL
                elif pellets & self.maze.bit_for(pos):
                    status |= CellStatus.PELLET
                if pos == chaser:
                    status |= CellStatus.CHASER
                if pos == ambusher:
                    status |= CellStatus.AMBUSHER
                result.append(int(status))
        return tuple(result)

    def _nearest_pellet_direction(self, start, pellets):
        if not pellets:
            return None
        queue = deque([(start, None)])
        visited = {start}
        while queue:
            pos, first_action = queue.popleft()
            if pos != start and pellets & self.maze.bit_for(pos):
                return first_action
            for action, (dx, dy) in ACTION_DELTAS.items():
                neighbor = (pos[0] + dx, pos[1] + dy)
                if neighbor not in visited and self.maze.is_open(neighbor):
                    visited.add(neighbor)
                    queue.append((neighbor, action if first_action is None else first_action))
        return None

    def encode(self, pacman, chaser, ambusher, pellets):
        return GameState(
            pacman=pacman,
            chaser=chaser,
            ambusher=ambusher,
            local_view=self.local_view(pacman, chaser, ambusher, pellets),
            nearest_pellet_direction=self._nearest_pellet_direction(pacman, pellets),
            pellets=pellets,
        )

    def from_observation(self, observation) -> GameState:
        """Rebuild the tabular state from a Gymnasium observation."""
        pacman = (int(observation["pacman"][0]), int(observation["pacman"][1]))
        chaser = (int(observation["chaser"][0]), int(observation["chaser"][1]))
        ambusher = (int(observation["ambusher"][0]), int(observation["ambusher"][1]))
        pellet_map = observation["pellets"]
        pellets = 0
        for position in self.maze.open_cells:
            x, y = position
            if pellet_map[y][x]:
                pellets |= self.maze.bit_for(position)
        return self.encode(pacman, chaser, ambusher, pellets)

"""Maze parsing, collision checks, and cached shortest-path helpers."""
from collections import deque
from typing import Dict, Iterable, List, Optional, Tuple
import random

from actions import ACTION_DELTAS, Action
from state import Position


class Maze:
    WALL = "#"
    FLOOR = "."

    def __init__(self, rows: Iterable[str]):
        self.rows = tuple(row.rstrip("\n") for row in rows)
        if not self.rows:
            raise ValueError("Maze cannot be empty")
        self.height = len(self.rows)
        self.width = len(self.rows[0])
        if any(len(row) != self.width for row in self.rows):
            raise ValueError("Every maze row must have the same width")
        invalid = {char for row in self.rows for char in row if char not in (self.WALL, self.FLOOR)}
        if invalid:
            raise ValueError(f"Unsupported maze characters: {sorted(invalid)}")

        self.open_cells: Tuple[Position, ...] = tuple(
            (x, y)
            for y, row in enumerate(self.rows)
            for x, value in enumerate(row)
            if value == self.FLOOR
        )
        self._open_set = set(self.open_cells)
        self.full_pellet_mask = 0
        for position in self.open_cells:
            self.full_pellet_mask |= self.bit_for(position)
        self._distance_cache: Dict[Position, Dict[Position, int]] = {}

    def is_open(self, position: Position) -> bool:
        return position in self._open_set

    def is_wall(self, position: Position) -> bool:
        return not self.is_open(position)

    def bit_at(self, position: Position) -> int:
        """Return the pellet bit corresponding to a maze cell."""
        return self.bit_for(position)

    def bit_for(self, position: Position) -> int:
        x, y = position
        return 1 << (y * self.width + x)

    def pellet_mask(self) -> int:
        mask = 0
        for position in self.open_cells:
            mask |= self.bit_for(position)
        return mask

    def neighbors(self, position: Position) -> List[Position]:
        x, y = position
        result = []
        for dx, dy in ACTION_DELTAS.values():
            candidate = (x + dx, y + dy)
            if self.is_open(candidate):
                result.append(candidate)
        return result

    def move(self, position: Position, action: Action) -> Optional[Position]:
        dx, dy = ACTION_DELTAS[action]
        candidate = (position[0] + dx, position[1] + dy)
        return candidate if self.is_open(candidate) else None

    def distance_map(self, target: Position) -> Dict[Position, int]:
        if target not in self._open_set:
            return {}
        cached = self._distance_cache.get(target)
        if cached is not None:
            return cached
        distances = {target: 0}
        queue = deque([target])
        while queue:
            current = queue.popleft()
            for neighbor in self.neighbors(current):
                if neighbor not in distances:
                    distances[neighbor] = distances[current] + 1
                    queue.append(neighbor)
        self._distance_cache[target] = distances
        return distances

    def nearest_pellet_direction(self, start: Position, pellet_mask: int) -> Optional[Action]:
        """Return the first action on a shortest path to the nearest pellet.

        BFS uses the maze corridors, not Manhattan distance, so walls are
        respected. If no pellets remain (or start is not an open cell), None
        is returned. Ties follow ACTION_DELTAS order: up, down, left, right.
        """
        if not self.is_open(start) or pellet_mask == 0:
            return None

        queue = deque([(start, None)])
        visited = {start}
        while queue:
            current, first_action = queue.popleft()
            if current != start and pellet_mask & self.bit_for(current):
                return first_action

            for action, (dx, dy) in ACTION_DELTAS.items():
                neighbor = (current[0] + dx, current[1] + dy)
                if neighbor in visited or not self.is_open(neighbor):
                    continue
                visited.add(neighbor)
                queue.append((neighbor, action if first_action is None else first_action))
        return None

    def shortest_next_step(
        self,
        start: Position,
        target: Position,
        rng: random.Random,
    ) -> Position:
        if start == target:
            return start
        distances = self.distance_map(target)
        candidates = [p for p in self.neighbors(start) if p in distances]
        if not candidates:
            return start
        best_distance = min(distances[p] for p in candidates)
        best = [p for p in candidates if distances[p] == best_distance]
        return rng.choice(best)

    def forward_target(
        self,
        start: Position,
        action: Optional[Action],
        steps: int = 2,
    ) -> Position:
        if action is None:
            return start
        dx, dy = ACTION_DELTAS[action]
        target = start
        for _ in range(max(0, steps)):
            candidate = (target[0] + dx, target[1] + dy)
            if not self.is_open(candidate):
                break
            target = candidate
        return target

    def connected(self) -> bool:
        if not self.open_cells:
            return False
        reached = set(self.distance_map(self.open_cells[0]))
        return len(reached) == len(self.open_cells)

    def signature(self) -> str:
        import hashlib
        return hashlib.sha256("\n".join(self.rows).encode("utf-8")).hexdigest()

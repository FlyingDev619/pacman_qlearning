"""Ghost-aware route prior with a one-turn probabilistic safety check."""
from heapq import heappop, heappush
from typing import Dict

from actions import ACTION_DELTAS, ALL_ACTIONS, Action
from maze import Maze
from state import GameState


class SafePelletPlanner:
    """Plan toward pellets while accounting for the ghosts' next scheduled moves.

    The route prior uses weighted Dijkstra for long-range pellet progress, then
    scores each legal first action against the exact one-turn movement
    distributions of both ghosts. It is used to initialize unseen Q-table rows
    and as the fallback for unseen states during evaluation/play.
    """

    def __init__(
        self,
        maze: Maze,
        risk_weight: float = 300.0,
        avoid_radius: int = 1,
    ):
        if risk_weight < 0 or avoid_radius < 0:
            raise ValueError("Invalid planner risk parameters")
        self.maze = maze
        self.risk_weight = float(risk_weight)
        self.avoid_radius = int(avoid_radius)

    def _route_action(self, state: GameState) -> Action:
        pacman = state.pacman
        ghosts = (state.chaser, state.ambusher)
        chaser_distances = self.maze.distance_map(state.chaser)
        ambusher_distances = self.maze.distance_map(state.ambusher)
        queue = [(0.0, pacman)]
        best_cost: Dict[tuple[int, int], float] = {pacman: 0.0}
        first_action: Dict[tuple[int, int], Action] = {}

        while queue:
            cost, position = heappop(queue)
            if cost > best_cost.get(position, float("inf")) + 1e-12:
                continue
            if position != pacman and state.pellets & self.maze.bit_for(position):
                return first_action[position]

            for action, (dx, dy) in ACTION_DELTAS.items():
                neighbor = (position[0] + dx, position[1] + dy)
                if not self.maze.is_open(neighbor) or neighbor in ghosts:
                    continue
                ghost_distance = min(
                    chaser_distances.get(neighbor, 10_000),
                    ambusher_distances.get(neighbor, 10_000),
                )
                if ghost_distance <= self.avoid_radius:
                    continue
                step_cost = 1.0 + self.risk_weight / (ghost_distance * ghost_distance)
                new_cost = cost + step_cost
                if new_cost + 1e-12 < best_cost.get(neighbor, float("inf")):
                    best_cost[neighbor] = new_cost
                    first_action[neighbor] = action if position == pacman else first_action[position]
                    heappush(queue, (new_cost, neighbor))

        escape_options = []
        for action in ALL_ACTIONS:
            neighbor = self.maze.move(pacman, action)
            if neighbor is None or neighbor in ghosts:
                continue
            nearest = min(
                self.maze.distance_map(ghost).get(neighbor, 10_000)
                for ghost in ghosts
            )
            escape_options.append((nearest, -int(action), action))
        if escape_options:
            return max(escape_options)[2]
        return Action.UP

    def choose_action(self, state: GameState) -> Action:
        """Return the lowest-risk weighted-Dijkstra pellet route action."""
        return self._route_action(state)

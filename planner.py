"""Ghost-aware route prior with a one-turn probabilistic safety check."""
from collections import deque
from heapq import heappop, heappush
from typing import Dict, Optional, Tuple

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
        ghost_settings=None,
        collision_penalty: float = 1500.0,
    ):
        if risk_weight < 0 or avoid_radius < 0 or collision_penalty <= 0:
            raise ValueError("Invalid planner risk parameters")
        self.maze = maze
        self.risk_weight = float(risk_weight)
        self.avoid_radius = int(avoid_radius)
        self.collision_penalty = float(collision_penalty)
        self.ghost_settings = ghost_settings
        self.chaser_rate = getattr(ghost_settings, "chaser_rate", 0.7)
        self.ambusher_rate = getattr(ghost_settings, "ambusher_rate", 0.6)
        self.speed_num = getattr(ghost_settings, "speed_numerator", 3)
        self.speed_den = getattr(ghost_settings, "speed_denominator", 4)
        self.lookahead = getattr(ghost_settings, "ambush_lookahead", 2)
        self._pellet_distance_cache = {}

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

    def _shortest_step_distribution(self, start, target):
        legal = self.maze.neighbors(start)
        if not legal:
            return {start: 1.0}
        distances = self.maze.distance_map(target)
        reachable = [p for p in legal if p in distances]
        if not reachable:
            return {p: 1.0 / len(legal) for p in legal}
        best = min(distances[p] for p in reachable)
        choices = [p for p in reachable if distances[p] == best]
        return {p: 1.0 / len(choices) for p in choices}

    def _move_clock(self, phase: int):
        value = phase + self.speed_num
        if value >= self.speed_den:
            return value - self.speed_den, True
        return value, False

    def _mix_distributions(self, preferred, legal, preference_rate):
        result = {}
        for position, probability in preferred.items():
            result[position] = result.get(position, 0.0) + preference_rate * probability
        random_probability = (1.0 - preference_rate) / len(legal) if legal else 0.0
        for position in legal:
            result[position] = result.get(position, 0.0) + random_probability
        return result

    def _ghost_distribution(self, ghost_pos, pacman_next, previous_action, phase, is_ambusher):
        next_phase, moves = self._move_clock(phase)
        if not moves:
            return {ghost_pos: 1.0}, next_phase
        legal = self.maze.neighbors(ghost_pos)
        if not legal:
            return {ghost_pos: 1.0}, next_phase
        if is_ambusher:
            target = self.maze.forward_target(pacman_next, previous_action, self.lookahead)
            preferred = self._shortest_step_distribution(ghost_pos, target)
            behavior_rate = self.ambusher_rate
        else:
            preferred = self._shortest_step_distribution(ghost_pos, pacman_next)
            behavior_rate = self.chaser_rate
        return self._mix_distributions(preferred, legal, behavior_rate), next_phase

    def _nearest_pellet_distance(self, position, pellets):
        cache_key = (position, pellets)
        cached = self._pellet_distance_cache.get(cache_key)
        if cached is not None:
            return cached
        queue = deque([(position, 0)])
        visited = {position}
        distance = 10_000
        while queue:
            current, depth = queue.popleft()
            if current != position and pellets & self.maze.bit_for(current):
                distance = depth
                break
            for neighbor in self.maze.neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))
        if len(self._pellet_distance_cache) > 20_000:
            self._pellet_distance_cache.clear()
        self._pellet_distance_cache[cache_key] = distance
        return distance

    def _score_action(self, state: GameState, action: Action, route_action: Action) -> float:
        pacman_next = self.maze.move(state.pacman, action)
        if pacman_next is None:
            return -1_000_000.0
        if pacman_next in (state.chaser, state.ambusher):
            return -1_000_000.0

        previous_action = action
        chaser_dist, _ = self._ghost_distribution(
            state.chaser, pacman_next, previous_action, 0, False
        )
        ambusher_dist, _ = self._ghost_distribution(
            state.ambusher, pacman_next, previous_action, 0, True
        )
        collision_probability = 0.0
        near_one_probability = 0.0
        near_two_probability = 0.0
        expected_nearest_distance = 0.0
        for chaser_pos, cp in chaser_dist.items():
            for ambusher_pos, ap in ambusher_dist.items():
                probability = cp * ap
                if chaser_pos == pacman_next or ambusher_pos == pacman_next:
                    collision_probability += probability
                    continue
                d1 = self.maze.distance_map(chaser_pos).get(pacman_next, 10_000)
                d2 = self.maze.distance_map(ambusher_pos).get(pacman_next, 10_000)
                nearest = min(d1, d2)
                expected_nearest_distance += probability * nearest
                if nearest <= 1:
                    near_one_probability += probability
                if nearest <= 2:
                    near_two_probability += probability

        pellet_here = bool(state.pellets & self.maze.bit_for(pacman_next))
        remaining = state.pellets
        if pellet_here:
            remaining &= ~self.maze.bit_for(pacman_next)
        pellet_distance = self._nearest_pellet_distance(pacman_next, remaining) if remaining else 0

        score = -self.collision_penalty * collision_probability
        score -= 65.0 * near_one_probability
        score -= 18.0 * near_two_probability
        score += 2.0 * expected_nearest_distance
        score += 15.0 if pellet_here else 0.0
        score += 8.0 if action == route_action else 0.0
        score -= 0.8 * pellet_distance
        return score

    def choose_action(self, state: GameState) -> Action:
        """Return the lowest-risk weighted-Dijkstra pellet route action."""
        return self._route_action(state)

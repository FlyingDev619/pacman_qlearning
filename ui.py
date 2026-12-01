"""Polished, play-only Pygame interface for the saved Pac-Man agent."""
from pathlib import Path
from typing import Optional, Tuple
import math

import pygame

from actions import Action
from config import (
    BOARD_X,
    BOARD_Y,
    CELL_SIZE,
    GameSettings,
    Q_TABLE_PATH,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from gym_environment import PacmanGymEnv
from maze import Maze
from planner import SafePelletPlanner
from q_agent import QLearningAgent


PROJECT_DIR = Path(__file__).resolve().parent

# A restrained arcade palette: deep navy surfaces, electric-blue maze walls,
# warm Pac-Man yellow, and distinct ghost colors.
C = {
    "background": (7, 11, 22),
    "background_glow": (10, 19, 37),
    "panel": (14, 23, 40),
    "card": (18, 30, 51),
    "card_lift": (23, 39, 64),
    "border": (39, 57, 84),
    "border_soft": (29, 44, 67),
    "text": (239, 244, 252),
    "muted": (148, 166, 192),
    "faint": (100, 120, 151),
    "yellow": (255, 215, 72),
    "yellow_soft": (255, 232, 150),
    "blue": (73, 139, 255),
    "blue_deep": (28, 62, 119),
    "green": (66, 207, 151),
    "red": (249, 87, 105),
    "pink": (231, 112, 190),
    "cyan": (90, 190, 245),
    "floor": (9, 17, 31),
    "floor_line": (16, 29, 48),
    "wall_outer": (27, 58, 112),
    "wall_inner": (23, 47, 91),
    "wall_edge": (61, 110, 183),
    "pellet": (255, 223, 164),
}


class Button:
    """Small reusable button with hover, disabled, and active states."""

    def __init__(
        self,
        rect,
        text: str,
        *,
        fill: Tuple[int, int, int] = C["blue"],
        text_color: Tuple[int, int, int] = C["text"],
        font_size: int = 17,
    ):
        self.rect = pygame.Rect(rect)
        self.text = text
        self.fill = fill
        self.text_color = text_color
        self.font_size = font_size

    def clicked(self, event) -> bool:
        return (
            event.type == pygame.MOUSEBUTTONDOWN
            and event.button == 1
            and self.rect.collidepoint(event.pos)
        )

    def draw(self, surface, font, mouse_pos, enabled: bool = True, active: bool = False):
        hovered = enabled and self.rect.collidepoint(mouse_pos)
        if not enabled:
            fill = (35, 48, 67)
            text_color = (100, 117, 142)
            border = (48, 62, 82)
        elif active:
            fill = (37, 89, 154)
            text_color = C["text"]
            border = (103, 166, 255)
        elif hovered:
            fill = tuple(min(255, v + 18) for v in self.fill)
            text_color = self.text_color
            border = (117, 166, 226)
        else:
            fill = self.fill
            text_color = self.text_color
            border = tuple(min(255, v + 22) for v in self.fill)

        shadow = self.rect.move(0, 3)
        pygame.draw.rect(surface, (4, 8, 17), shadow, border_radius=11)
        pygame.draw.rect(surface, fill, self.rect, border_radius=11)
        pygame.draw.rect(surface, border, self.rect, 1, border_radius=11)
        label = font.render(self.text, True, text_color)
        surface.blit(label, label.get_rect(center=self.rect.center))


class GameBoard:
    """Cached maze renderer with animated-looking Pac-Man and ghost sprites."""

    def __init__(self, maze: Maze, cell_size: int = CELL_SIZE):
        self.maze = maze
        self.cell_size = cell_size
        self.width = maze.width * cell_size
        self.height = maze.height * cell_size
        self.background = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        self._build_static_layer()

    def _build_static_layer(self):
        size = self.cell_size
        self.background.fill(C["floor"])
        for y, row in enumerate(self.maze.rows):
            for x, value in enumerate(row):
                rect = pygame.Rect(x * size, y * size, size, size)
                if value == Maze.WALL:
                    outer = rect.inflate(-2, -2)
                    inner = rect.inflate(-6, -6)
                    pygame.draw.rect(self.background, C["wall_outer"], outer, border_radius=8)
                    pygame.draw.rect(self.background, C["wall_inner"], inner, border_radius=6)
                    pygame.draw.line(
                        self.background,
                        C["wall_edge"],
                        (inner.left + 5, inner.top + 2),
                        (inner.right - 5, inner.top + 2),
                        2,
                    )
                else:
                    pygame.draw.rect(self.background, C["floor_line"], rect, 1)

    def draw(self, surface, state, pacman_direction: Action):
        surface.blit(self.background, (BOARD_X, BOARD_Y))
        # Pellets are dynamic, while the wall/floor layer is cached.
        for x, y in self.maze.open_cells:
            if state.pellets & self.maze.bit_for((x, y)):
                center = self._center((x, y))
                pygame.draw.circle(surface, (88, 75, 58), center, 5)
                pygame.draw.circle(surface, C["pellet"], center, 3)
                pygame.draw.circle(surface, (255, 247, 221), (center[0] - 1, center[1] - 1), 1)

        self._draw_pacman(surface, state.pacman, pacman_direction)
        self._draw_ghost(surface, state.chaser, C["red"], eye_direction=(1, 0))
        self._draw_ghost(surface, state.ambusher, C["pink"], eye_direction=(-1, 0))

    def _center(self, position):
        return (
            BOARD_X + position[0] * self.cell_size + self.cell_size // 2,
            BOARD_Y + position[1] * self.cell_size + self.cell_size // 2,
        )

    def _draw_pacman(self, surface, position, direction):
        cx, cy = self._center(position)
        radius = self.cell_size // 2 - 5
        pygame.draw.circle(surface, (110, 85, 24), (cx, cy + 2), radius + 1)
        pygame.draw.circle(surface, C["yellow"], (cx, cy), radius)

        angles = {
            Action.RIGHT: 0.0,
            Action.DOWN: math.pi / 2,
            Action.LEFT: math.pi,
            Action.UP: -math.pi / 2,
        }
        angle = angles.get(direction, 0.0)
        mouth = 0.42
        p1 = (int(cx + math.cos(angle - mouth) * radius * 1.12),
              int(cy + math.sin(angle - mouth) * radius * 1.12))
        p2 = (int(cx + math.cos(angle + mouth) * radius * 1.12),
              int(cy + math.sin(angle + mouth) * radius * 1.12))
        pygame.draw.polygon(surface, C["floor"], [(cx, cy), p1, p2])
        pygame.draw.circle(surface, C["yellow_soft"], (cx - 5, cy - 6), 3)

    def _draw_ghost(self, surface, position, color, eye_direction=(1, 0)):
        cx, cy = self._center(position)
        radius = self.cell_size // 2 - 6
        # Soft shadow and classic rounded ghost silhouette.
        pygame.draw.ellipse(surface, (4, 8, 16), (cx - radius, cy + 9, radius * 2, 8))
        pygame.draw.circle(surface, color, (cx, cy - 2), radius)
        pygame.draw.rect(surface, color, (cx - radius, cy - 2, radius * 2, radius + 11))
        foot_y = cy + radius + 8
        foot_width = (radius * 2) / 3
        for index in range(3):
            left = cx - radius + index * foot_width
            pygame.draw.polygon(
                surface,
                color,
                [(int(left), int(foot_y - 4)),
                 (int(left + foot_width / 2), int(foot_y)),
                 (int(left + foot_width), int(foot_y - 4))],
            )

        # Eyes look in a subtle direction so the ghosts feel less static.
        eye_y = cy - 3
        eye_dx = eye_direction[0] * 1.5
        for eye_x in (cx - 5, cx + 5):
            pygame.draw.ellipse(surface, (250, 252, 255), (eye_x - 3, eye_y - 5, 7, 10))
            pygame.draw.circle(surface, (24, 35, 57), (int(eye_x + eye_dx), eye_y - 1), 2)


class PacmanUI:
    """Simple play-only interface for the saved Pac-Man agent."""

    def __init__(self, maze: Maze, settings: Optional[GameSettings] = None):
        pygame.init()
        pygame.display.set_caption("Pac-Man")
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()

        self.font = pygame.font.SysFont("arial", 17)
        self.small_font = pygame.font.SysFont("arial", 14)
        self.tiny_font = pygame.font.SysFont("arial", 12)
        self.medium_font = pygame.font.SysFont("arial", 23, bold=True)
        self.title_font = pygame.font.SysFont("arial", 34, bold=True)
        self.number_font = pygame.font.SysFont("arial", 30, bold=True)

        self.maze = maze
        self.environment = PacmanGymEnv(maze, settings)
        self.board = GameBoard(maze)
        self.planner = SafePelletPlanner(maze)
        self.agent_path = PROJECT_DIR / Q_TABLE_PATH
        self.agent: Optional[QLearningAgent] = None
        self.message = "Press START AGENT or use the arrow keys."
        self._load_agent(show_message=True)

        self.autoplay = False
        self.manual_mode = False
        self.running = True
        self.move_interval_ms = 190
        self.last_move_time = 0
        self.pacman_direction = Action.RIGHT
        self.elapsed_seconds = 0.0
        self.last_clock_tick = pygame.time.get_ticks()
        self.clock_active = False
        self._distance_cache_step = -1
        self._ghost_distances = (None, None)

        self.total_pellets = max(1, len(self.maze.open_cells) - 1)
        self.panel_x = 676
        self.panel_w = WINDOW_WIDTH - self.panel_x - 24

        # Only the essential actions are shown. Keyboard shortcuts remain available.
        self.play_button = Button((676, 552, 300, 58), "START AGENT", fill=(45, 119, 224))
        self.reset_button = Button((990, 552, 166, 58), "NEW GAME", fill=(75, 88, 112))
        self.slower_button = Button((868, 635, 42, 38), "−", fill=(43, 62, 91))
        self.faster_button = Button((1100, 635, 42, 38), "+", fill=(43, 62, 91))

        self._draw_static_background()

    def _load_agent(self, show_message: bool = True):
        try:
            self.agent = QLearningAgent.load(
                self.agent_path,
                expected_maze_signature=self.maze.signature(),
                allow_maze_mismatch=True,
            )
            if show_message:
                self.message = (
                    "Saved agent loaded without checking maze compatibility; "
                    "it may perform poorly."
                )
        except FileNotFoundError:
            self.agent = None
            if show_message:
                self.message = "No saved agent found. Use the arrow keys to play manually."
        except (ValueError, OSError) as exc:
            self.agent = None
            if show_message:
                self.message = f"Agent could not be loaded: {exc}"

    def _draw_static_background(self):
        self.background = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.background.fill(C["background"])
        pygame.draw.ellipse(self.background, C["background_glow"], (-260, -390, 1050, 700))
        pygame.draw.line(self.background, C["border_soft"], (24, 91), (WINDOW_WIDTH - 24, 91), 1)

        # The maze gets the visual priority; the right side is a compact HUD.
        frame = pygame.Rect(20, 101, 624, 624)
        pygame.draw.rect(self.background, (4, 8, 17), frame.move(0, 5), border_radius=20)
        pygame.draw.rect(self.background, C["panel"], frame, border_radius=20)
        pygame.draw.rect(self.background, C["border"], frame, 1, border_radius=20)

        for rect in (
            (676, 112, 480, 88),   # status
            (676, 212, 480, 102),  # score and pellets
            (676, 326, 480, 104),  # progress
            (676, 442, 480, 84),   # ghost distance
            (676, 538, 480, 158),  # controls
        ):
            self._card(self.background, rect)

    @staticmethod
    def _card(surface, rect):
        pygame.draw.rect(surface, C["card"], rect, border_radius=15)
        pygame.draw.rect(surface, C["border_soft"], rect, 1, border_radius=15)

    def run(self):
        while self.running:
            self._update_clock()
            self._handle_events()
            self._advance_autoplay()
            self._draw()
            self.clock.tick(60)
        pygame.quit()

    def _update_clock(self):
        now = pygame.time.get_ticks()
        delta_ms = max(0, now - self.last_clock_tick)
        self.last_clock_tick = now
        if self.clock_active and not self.environment.done:
            self.elapsed_seconds += delta_ms / 1000.0

    def _toggle_autoplay(self):
        if self.environment.done:
            self.message = "Game finished. Press NEW GAME to play again."
            return
        if self.agent is None:
            self.message = "No saved agent found. Use the arrow keys to play manually."
            return

        self.autoplay = not self.autoplay
        self.clock_active = self.autoplay or self.manual_mode
        if self.autoplay:
            self.last_move_time = pygame.time.get_ticks()
            self.message = "Agent is playing. Press SPACE to pause."
        else:
            self.message = "Agent paused. Use the arrows or press SPACE to resume."

    def _reset_game(self):
        self.autoplay = False
        self.manual_mode = False
        self.environment.reset()
        self.pacman_direction = Action.RIGHT
        self.elapsed_seconds = 0.0
        self.clock_active = False
        self.last_move_time = pygame.time.get_ticks()
        self._distance_cache_step = -1
        self.message = "New maze. Collect every pellet to win."

    def _perform_manual_action(self, action: Action):
        if self.environment.done:
            return
        self.manual_mode = True
        self.clock_active = True
        self.pacman_direction = action
        _, _, done, _, info = self.environment.step(int(action))
        if done:
            self._handle_terminal(info)
        else:
            self.message = "Manual play. Press SPACE to let the agent take over."

    def _step_agent(self):
        if self.agent is None:
            self.message = "No saved agent found. Use the arrow keys instead."
            return
        if self.environment.done:
            self.message = "Game finished. Press NEW GAME to play again."
            return

        route_prior = self.planner.choose_action(self.environment.state)
        action = self.agent.greedy_action(
            self.environment.state,
            preferred_action=route_prior,
        )
        self.pacman_direction = action
        _, _, done, _, info = self.environment.step(int(action))
        if done:
            self.autoplay = False
            self.clock_active = False
            self._handle_terminal(info)

    def _handle_terminal(self, info):
        self.autoplay = False
        self.clock_active = False
        if info.get("won"):
            self.message = "Maze cleared! Every pellet collected."
        else:
            self.message = "Caught by a ghost. Press NEW GAME to try again."

    def _change_speed(self, delta_ms: int):
        self.move_interval_ms = max(80, min(500, self.move_interval_ms + delta_ms))

    def _handle_events(self):
        key_to_action = {
            pygame.K_UP: Action.UP,
            pygame.K_DOWN: Action.DOWN,
            pygame.K_LEFT: Action.LEFT,
            pygame.K_RIGHT: Action.RIGHT,
        }

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                continue

            if self.play_button.clicked(event):
                self._toggle_autoplay()
            elif self.reset_button.clicked(event):
                self._reset_game()
            elif self.slower_button.clicked(event):
                self._change_speed(30)
            elif self.faster_button.clicked(event):
                self._change_speed(-30)

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self._toggle_autoplay()
                elif event.key == pygame.K_r:
                    self._reset_game()
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    self._change_speed(30)
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    self._change_speed(-30)
                elif event.key in key_to_action and not self.autoplay:
                    self._perform_manual_action(key_to_action[event.key])

    def _advance_autoplay(self):
        if not self.autoplay or self.agent is None or self.environment.done:
            return
        now = pygame.time.get_ticks()
        if now - self.last_move_time < self.move_interval_ms:
            return
        self.last_move_time = now
        self._step_agent()

    @staticmethod
    def _text(surface, text, font, color, pos, anchor="topleft"):
        rendered = font.render(str(text), True, color)
        rect = rendered.get_rect()
        setattr(rect, anchor, pos)
        surface.blit(rendered, rect)

    def _draw_progress(self, x, y, width, percent):
        height = 10
        track = pygame.Rect(x, y, width, height)
        pygame.draw.rect(self.screen, (8, 15, 27), track, border_radius=5)
        fill_width = int(width * max(0.0, min(1.0, percent)))
        if fill_width > 0:
            fill = pygame.Rect(x, y, max(8, fill_width), height)
            pygame.draw.rect(self.screen, C["yellow"], fill, border_radius=5)

    def _format_status(self):
        if self.environment.won:
            return "MAZE CLEARED", C["green"]
        if self.environment.done:
            return "CAUGHT", C["red"]
        if self.autoplay:
            return "AGENT PLAYING", C["green"]
        if self.manual_mode:
            return "MANUAL PLAY", C["yellow"]
        if self.environment.steps:
            return "PAUSED", C["yellow"]
        return "READY", C["text"]

    def _get_ghost_distances(self):
        """Return shortest-path distances from Pac-Man to both ghosts."""
        if self._distance_cache_step != self.environment.steps:
            state = self.environment.state
            distance_map = self.maze.distance_map(state.pacman)
            self._ghost_distances = (
                distance_map.get(state.chaser),
                distance_map.get(state.ambusher),
            )
            self._distance_cache_step = self.environment.steps
        return self._ghost_distances

    def _threat_status(self):
        if self.environment.won:
            return "SAFE", C["green"]
        if self.environment.done:
            return "CAUGHT", C["red"]
        distances = [distance for distance in self._get_ghost_distances() if distance is not None]
        nearest = min(distances) if distances else 999
        if nearest <= 2:
            return "DANGER", C["red"]
        if nearest <= 4:
            return "NEAR", C["yellow"]
        return "SAFE", C["green"]

    def _draw(self):
        self.screen.blit(self.background, (0, 0))

        # Minimal header.
        self._text(self.screen, "PAC-MAN", self.title_font, C["yellow"], (28, 23))
        self._text(self.screen, "CLEAR THE MAZE", self.small_font, C["muted"], (211, 43))
        self._text(self.screen, "15 × 15", self.small_font, C["muted"], (640, 45), anchor="topright")
        self.board.draw(self.screen, self.environment.state, self.pacman_direction)

        state = self.environment.state
        remaining = state.remaining_pellets
        eaten = self.total_pellets - remaining
        progress = eaten / self.total_pellets
        status, status_color = self._format_status()

        # One clear status line.
        self._text(self.screen, "STATUS", self.tiny_font, C["muted"], (696, 128))
        pygame.draw.circle(self.screen, status_color, (704, 169), 6)
        self._text(self.screen, status, self.medium_font, C["text"], (720, 151))
        agent_note = "Saved agent ready" if self.agent is not None else "Manual controls only — no saved agent"
        self._text(self.screen, agent_note, self.tiny_font, C["muted"], (696, 180))

        # Two useful numbers, no redundant moves/time cards.
        divider_x = 916
        pygame.draw.line(self.screen, C["border_soft"], (divider_x, 230), (divider_x, 296), 1)
        self._text(self.screen, "SCORE", self.tiny_font, C["muted"], (696, 230))
        self._text(self.screen, f"{int(self.environment.score):,}", self.number_font,
                   C["yellow"], (696, 251))
        self._text(self.screen, "PELLETS LEFT", self.tiny_font, C["muted"], (944, 230))
        self._text(self.screen, f"{remaining}", self.number_font, C["text"], (944, 251))

        # A single progress indicator makes completion immediately legible.
        self._text(self.screen, "MAZE PROGRESS", self.small_font, C["text"], (696, 344))
        self._text(self.screen, f"{progress * 100:.0f}%", self.medium_font,
                   C["yellow"], (1137, 337), anchor="topright")
        self._draw_progress(696, 382, 440, progress)
        self._text(self.screen, f"{eaten} of {self.total_pellets} pellets collected",
                   self.tiny_font, C["muted"], (696, 398))

        # One combined ghost warning replaces the large radar section.
        chaser_distance, ambusher_distance = self._get_ghost_distances()
        threat, threat_color = self._threat_status()
        chaser_text = "—" if chaser_distance is None else str(chaser_distance)
        ambusher_text = "—" if ambusher_distance is None else str(ambusher_distance)
        self._text(self.screen, "GHOSTS", self.tiny_font, C["muted"], (696, 458))
        badge = pygame.Rect(1034, 454, 102, 27)
        badge_fill = (68, 34, 44) if threat_color == C["red"] else (
            (69, 57, 30) if threat_color == C["yellow"] else (24, 69, 61)
        )
        pygame.draw.rect(self.screen, badge_fill, badge, border_radius=9)
        self._text(self.screen, threat, self.tiny_font, threat_color, badge.center, anchor="center")
        self._text(
            self.screen,
            f"Chaser  {chaser_text} tiles     Ambusher  {ambusher_text} tiles",
            self.small_font,
            C["text"],
            (696, 482),
        )

        # Main controls: one primary action, one reset, and a compact speed setting.
        mouse_pos = pygame.mouse.get_pos()
        self.play_button.text = "PAUSE AGENT" if self.autoplay else "START AGENT"
        self.play_button.draw(self.screen, self.font, mouse_pos, enabled=self.agent is not None,
                              active=self.autoplay)
        self.reset_button.draw(self.screen, self.small_font, mouse_pos)

        self._text(self.screen, "SPEED", self.tiny_font, C["muted"], (696, 648))
        self.slower_button.draw(self.screen, self.font, mouse_pos)
        self._text(self.screen, f"{self.move_interval_ms} ms / move", self.small_font,
                   C["text"], (1005, 654), anchor="midtop")
        self.faster_button.draw(self.screen, self.font, mouse_pos)

        self._text(
            self.screen,
            "ARROWS  MOVE     SPACE  PLAY / PAUSE     R  RESTART     − / +  SPEED",
            self.tiny_font,
            C["muted"],
            (696, 712),
        )
        message_color = C["green"] if self.environment.won else (
            C["red"] if self.environment.done else C["faint"]
        )
        clipped_message = self.message if len(self.message) <= 68 else self.message[:65] + "..."
        self._text(self.screen, clipped_message, self.tiny_font, message_color, (30, 750))
        pygame.display.flip()

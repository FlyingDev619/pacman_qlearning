"""Reward calculation is isolated so reward shaping can be changed independently."""
from config import RewardSettings


class RewardModel:
    def __init__(self, settings: RewardSettings | None = None):
        self.settings = settings or RewardSettings()

    def movement_reward(self, moved: bool) -> float:
        # A blocked move receives the wall penalty instead of the normal
        # movement penalty; the two values are not stacked.
        return self.settings.step if moved else self.settings.wall

    def pellet_reward(self) -> float:
        return self.settings.pellet

    def caught_reward(self) -> float:
        return self.settings.caught

    def win_reward(self) -> float:
        return self.settings.win

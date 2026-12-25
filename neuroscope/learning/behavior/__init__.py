"""Virtual tasks that a network controls."""

from neuroscope.learning.behavior.maze import Maze
from neuroscope.learning.behavior.tasks import (
    CONDITIONS,
    GAMES,
    REWARD,
    RewardSettings,
    play,
)

__all__ = ["CONDITIONS", "GAMES", "REWARD", "Maze", "RewardSettings", "play"]

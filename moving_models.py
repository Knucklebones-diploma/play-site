from abc import ABC
from random import choice

from knuclebones_core import Game


class MovingAi(ABC):
    def __init__(self, game: Game):
        self.game = game

    def move(self, dice):
        pass


class LeftMover(MovingAi):
    def move(self, dice):
        available_moves = self.game.available_moves()

        if len(available_moves) != 0:
            self.game.make_move(dice, available_moves[0])


class RightMover(MovingAi):
    def move(self, dice):
        available_moves = self.game.available_moves()

        if len(available_moves) != 0:
            self.game.make_move(dice, available_moves[-1])

class RandomMover(MovingAi):
    def move(self, dice):
        available_moves = self.game.available_moves()

        if len(available_moves) != 0:
            self.game.make_move(dice, choice(available_moves))

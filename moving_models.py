from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from random import choice

from knuclebones_core import Game

from opponent_ids import OpponentId


class OpponentCategory(StrEnum):
    ALGORITHMS = 'algorithms'
    AI = 'ai'


@dataclass(frozen=True)
class OpponentMetadata:
    interface_title: str
    value: OpponentId
    category: OpponentCategory


class MovingAi(ABC):
    @classmethod
    @abstractmethod
    def metadata(cls) -> OpponentMetadata:
        raise NotImplementedError

    def __init__(self, game: Game) -> None:
        self.game = game

    def move(self, dice: int) -> None:
        pass


class LeftMover(MovingAi):
    @classmethod
    def metadata(cls) -> OpponentMetadata:
        return OpponentMetadata(
            interface_title='Left Mover',
            value=OpponentId.LEFT_MOVER,
            category=OpponentCategory.ALGORITHMS,
        )

    def move(self, dice: int) -> None:
        available_moves = self.game.available_moves()

        if len(available_moves) != 0:
            self.game.make_move(dice, available_moves[0])


class RightMover(MovingAi):
    @classmethod
    def metadata(cls) -> OpponentMetadata:
        return OpponentMetadata(
            interface_title='Right Mover',
            value=OpponentId.RIGHT_MOVER,
            category=OpponentCategory.ALGORITHMS,
        )

    def move(self, dice: int) -> None:
        available_moves = self.game.available_moves()

        if len(available_moves) != 0:
            self.game.make_move(dice, available_moves[-1])


class RandomMover(MovingAi):
    @classmethod
    def metadata(cls) -> OpponentMetadata:
        return OpponentMetadata(
            interface_title='Random Mover',
            value=OpponentId.RANDOM_MOVER,
            category=OpponentCategory.AI,
        )

    def move(self, dice: int) -> None:
        available_moves = self.game.available_moves()

        if len(available_moves) != 0:
            self.game.make_move(dice, choice(available_moves))

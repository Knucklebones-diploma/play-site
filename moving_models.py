from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from random import choice
from typing import TYPE_CHECKING

from knuclebones_core import Config, Game

from opponent_ids import OpponentId

if TYPE_CHECKING:
    from model_cache import NpzModelCache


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

    @classmethod
    async def is_available(cls, config: Config, model_cache: NpzModelCache) -> bool:
        return True

    def __init__(self, game: Game, *, model_cache: NpzModelCache | None = None) -> None:
        self.game = game
        self.model_cache = model_cache

    async def move(self, dice: int) -> None:
        pass


class LeftMover(MovingAi):
    @classmethod
    def metadata(cls) -> OpponentMetadata:
        return OpponentMetadata(
            interface_title='Left Mover',
            value=OpponentId.LEFT_MOVER,
            category=OpponentCategory.ALGORITHMS,
        )

    async def move(self, dice: int) -> None:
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

    async def move(self, dice: int) -> None:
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

    async def move(self, dice: int) -> None:
        available_moves = self.game.available_moves()

        if len(available_moves) != 0:
            self.game.make_move(dice, choice(available_moves))

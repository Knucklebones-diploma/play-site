from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from knuclebones_ai_play import (
    BasePlayer,
    GreedyPlayer,
    LeftPlayer,
    OptimalPlayer,
    RandomPlayer,
    ReinforceV1Player,
    ReinforceV2Player,
    RightPlayer,
)
from knuclebones_core import Config

from opponent_ids import OpponentId

if TYPE_CHECKING:
    from model_cache import NpzModelCache
    from optimal_values_store import OptimalValuesStore


class OpponentCategory(StrEnum):
    ALGORITHMS = 'algorithms'
    AI = 'ai'


@dataclass(frozen=True)
class OpponentMetadata:
    interface_title: str
    value: OpponentId
    category: OpponentCategory


class WebOpponent(BasePlayer):
    @classmethod
    @abstractmethod
    def metadata(cls) -> OpponentMetadata:
        raise NotImplementedError

    @classmethod
    async def is_available(
        cls, config: Config, model_cache: NpzModelCache, *, optimal_values: OptimalValuesStore | None = None,
    ) -> bool:
        return True


class LeftOpponent(LeftPlayer, WebOpponent):
    @classmethod
    def metadata(cls) -> OpponentMetadata:
        return OpponentMetadata(
            interface_title='Крайний левый столбец',
            value=OpponentId.LEFT_MOVER,
            category=OpponentCategory.ALGORITHMS,
        )


class RightOpponent(RightPlayer, WebOpponent):
    @classmethod
    def metadata(cls) -> OpponentMetadata:
        return OpponentMetadata(
            interface_title='Крайний правый столбец',
            value=OpponentId.RIGHT_MOVER,
            category=OpponentCategory.ALGORITHMS,
        )


class RandomOpponent(RandomPlayer, WebOpponent):
    @classmethod
    def metadata(cls) -> OpponentMetadata:
        return OpponentMetadata(
            interface_title='Случайный ход',
            value=OpponentId.RANDOM_MOVER,
            category=OpponentCategory.ALGORITHMS,
        )


class GreedyOpponent(GreedyPlayer, WebOpponent):
    @classmethod
    def metadata(cls) -> OpponentMetadata:
        return OpponentMetadata(
            interface_title='Жадный алгоритм',
            value=OpponentId.GREEDY_MOVER,
            category=OpponentCategory.ALGORITHMS,
        )


class ReinforceV1Opponent(ReinforceV1Player, WebOpponent):
    @classmethod
    def metadata(cls) -> OpponentMetadata:
        return OpponentMetadata(
            interface_title='Нейросеть, версия 1',
            value=OpponentId.REINFORCE_V1,
            category=OpponentCategory.AI,
        )

    @classmethod
    async def is_available(
        cls, config: Config, model_cache: NpzModelCache, *, optimal_values: OptimalValuesStore | None = None,
    ) -> bool:
        return await model_cache.supports(OpponentId.REINFORCE_V1, config)


class ReinforceV2Opponent(ReinforceV2Player, WebOpponent):
    @classmethod
    def metadata(cls) -> OpponentMetadata:
        return OpponentMetadata(
            interface_title='Нейросеть, версия 2',
            value=OpponentId.REINFORCE_V2,
            category=OpponentCategory.AI,
        )

    @classmethod
    async def is_available(
        cls, config: Config, model_cache: NpzModelCache, *, optimal_values: OptimalValuesStore | None = None,
    ) -> bool:
        return await model_cache.supports(OpponentId.REINFORCE_V2, config)


class OptimalOpponent(OptimalPlayer, WebOpponent):
    @classmethod
    def metadata(cls) -> OpponentMetadata:
        return OpponentMetadata(
            interface_title='Оптимальный игрок',
            value=OpponentId.OPTIMAL,
            category=OpponentCategory.ALGORITHMS,
        )

    @classmethod
    async def is_available(
        cls, config: Config, model_cache: NpzModelCache, *, optimal_values: OptimalValuesStore | None = None,
    ) -> bool:
        return optimal_values is not None and await optimal_values.supports(config)

from knuclebones_ai_play import MoveInfo
from knuclebones_core import Config, Game
from starlette.concurrency import run_in_threadpool

from model_cache import ModelUnavailableError, NpzModelCache
from optimal_values_store import OptimalValuesStore
from web_opponents import (
    GreedyOpponent,
    LeftOpponent,
    OptimalOpponent,
    RandomOpponent,
    ReinforceV1Opponent,
    ReinforceV2Opponent,
    RightOpponent,
    WebOpponent,
)


ALGORITHM_OPPONENTS = (LeftOpponent, RightOpponent, RandomOpponent, GreedyOpponent, OptimalOpponent)


def opponents_for_config(config: Config) -> list[type[WebOpponent]]:
    if config.field_columns * config.field_rows > 1 and config.dice_sides >= 2:
        return [*ALGORITHM_OPPONENTS, ReinforceV1Opponent, ReinforceV2Opponent]
    return list(ALGORITHM_OPPONENTS)


async def make_opponent_move(
    opponent_class: type[WebOpponent], game: Game, dice: int, model_cache: NpzModelCache,
    *, optimal_values: OptimalValuesStore | None = None,
) -> None:
    actions = tuple(game.available_moves())
    if not actions:
        return

    current = game.current_player - 1
    position = MoveInfo(
        own=game.fields[current],
        opponent=game.fields[1 - current],
        dice_roll=dice,
        valid_actions=actions,
    )
    if issubclass(opponent_class, (ReinforceV1Opponent, ReinforceV2Opponent)):
        model = await model_cache.get(opponent_class.metadata().value, game.config)
        player = opponent_class(game.config, model)
        action = await run_in_threadpool(player.get_move, position)
    elif issubclass(opponent_class, OptimalOpponent):
        if optimal_values is None:
            raise ModelUnavailableError("Optimal position values are not configured")

        def get_optimal_move() -> int:
            with optimal_values.use(game.config) as values:
                return opponent_class(game.config, values).get_move(position)

        action = await run_in_threadpool(get_optimal_move)
    else:
        action = opponent_class(game.config).get_move(position)
    game.make_move(dice, action)

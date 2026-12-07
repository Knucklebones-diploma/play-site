from knuclebones_ai_play import MoveInfo
from knuclebones_core import Config, Game
from starlette.concurrency import run_in_threadpool

from model_cache import NpzModelCache
from web_opponents import (
    LeftOpponent,
    RandomOpponent,
    ReinforceV1Opponent,
    ReinforceV2Opponent,
    RightOpponent,
    WebOpponent,
)


OPPONENTS_BY_CONFIG: dict[Config, list[type[WebOpponent]]] = {
    Config(field_columns=3, field_rows=3, dice_sides=6): [LeftOpponent, RightOpponent, RandomOpponent],
    Config(field_columns=2, field_rows=2, dice_sides=6): [LeftOpponent, RightOpponent, RandomOpponent],
}


def opponents_for_config(config: Config) -> list[type[WebOpponent]]:
    opponents = OPPONENTS_BY_CONFIG.get(config, [])
    if config.field_columns * config.field_rows > 1 and config.dice_sides >= 2:
        return [*opponents, ReinforceV1Opponent, ReinforceV2Opponent]
    return opponents


async def make_opponent_move(
    opponent_class: type[WebOpponent], game: Game, dice: int, model_cache: NpzModelCache,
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
    else:
        action = opponent_class(game.config).get_move(position)
    game.make_move(dice, action)

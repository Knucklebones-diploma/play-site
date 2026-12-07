import asyncio
from unittest.mock import AsyncMock, Mock

from knuclebones_core import Config, Game
import numpy as np
import pytest

from model_cache import ModelUnavailableError
from moving_models import OpponentCategory
from opponent_ids import OpponentId
from reinforce_v1_mover import ReinforceV1Mover


@pytest.mark.parametrize("player", [1, 2])
def test_mover_passes_position_relative_to_current_player_and_applies_move(player):
    config = Config(3, 3, 6)
    game = Game.from_field_strs("6**.222.***", "3**.6**.11*", start_player=player, config=config)
    own = game.fields[player - 1].to_matrix()
    opponent = game.fields[1 - (player - 1)].to_matrix()
    actions = game.available_moves()
    before = str(game.fields[player - 1])
    model = Mock()
    model.get_action.return_value = 0
    cache = Mock(get=AsyncMock(return_value=model))

    asyncio.run(ReinforceV1Mover(game, model_cache=cache).move(5))

    cache.get.assert_awaited_once_with((OpponentId.REINFORCE_V1, config))
    args, kwargs = model.get_action.call_args
    assert args == (own, opponent, 5, actions)
    assert isinstance(kwargs["rng"], np.random.Generator)
    assert str(game.fields[player - 1]) != before
    assert game.fields[player - 1].field[0].cells[-1] == 5


def test_finished_game_does_not_load_model():
    game = Game.from_field_strs("111.111.111", "***.***.***", config=Config(3, 3, 6))
    cache = Mock()
    before = tuple(map(str, game.fields))
    asyncio.run(ReinforceV1Mover(game, model_cache=cache).move(6))
    cache.get.assert_not_called()
    assert tuple(map(str, game.fields)) == before


def test_missing_cache_raises_without_changing_game():
    game = Game(Config(3, 3, 6))
    before = tuple(map(str, game.fields))
    with pytest.raises(ModelUnavailableError, match="cache is not configured"):
        asyncio.run(ReinforceV1Mover(game).move(6))
    assert tuple(map(str, game.fields)) == before


def test_metadata_and_availability_do_not_load_weights():
    cache = Mock()
    cache.is_configured.return_value = True
    metadata = ReinforceV1Mover.metadata()
    assert metadata.value == OpponentId.REINFORCE_V1
    assert metadata.category == OpponentCategory.AI
    assert ReinforceV1Mover.is_available(Config(3, 3, 6), cache)
    cache.is_configured.assert_called_once_with((OpponentId.REINFORCE_V1, Config(3, 3, 6)))
    cache.get.assert_not_called()

import asyncio
from dataclasses import asdict
from threading import get_ident
from unittest.mock import AsyncMock, Mock

from knuclebones_core import Config, Game
import pytest

from model_cache import ModelUnavailableError
from opponent_ids import OpponentId
from opponent_registry import make_opponent_move
from web_opponents import OpponentCategory, ReinforceV1Opponent


@pytest.mark.parametrize("player", [1, 2])
def test_v1_runs_in_worker_and_applies_move_for_current_player(player):
    config = Config(2, 3, 2)
    game = Game.from_field_strs("2**.222", "1**.2**", start_player=player, config=config)
    own = game.fields[player - 1].to_matrix()
    opponent = game.fields[1 - (player - 1)].to_matrix()
    actions = tuple(game.available_moves())
    before = str(game.fields[player - 1])
    event_loop_thread = get_ident()

    def get_action(*args, **kwargs):
        assert get_ident() != event_loop_thread
        return 0

    model = Mock()
    model.get_action.side_effect = get_action
    cache = Mock(get=AsyncMock(return_value=model))

    asyncio.run(make_opponent_move(ReinforceV1Opponent, game, 2, cache))

    cache.get.assert_awaited_once_with(OpponentId.REINFORCE_V1, config)
    args, kwargs = model.get_action.call_args
    assert args == (own, opponent, 2, actions)
    assert kwargs["config"] == asdict(config)
    assert str(game.fields[player - 1]) != before
    assert game.fields[player - 1].field[0].cells[-1] == 2


def test_finished_game_does_not_load_model():
    game = Game.from_field_strs("111.111.111", "***.***.***", config=Config(3, 3, 6))
    cache = Mock()
    before = tuple(map(str, game.fields))
    asyncio.run(make_opponent_move(ReinforceV1Opponent, game, 6, cache))
    cache.get.assert_not_called()
    assert tuple(map(str, game.fields)) == before


def test_unavailable_model_raises_without_changing_game():
    game = Game(Config(3, 3, 6))
    cache = Mock(get=AsyncMock(side_effect=ModelUnavailableError("REINFORCE V1 is not configured")))
    before = tuple(map(str, game.fields))
    with pytest.raises(ModelUnavailableError, match="REINFORCE V1 is not configured"):
        asyncio.run(make_opponent_move(ReinforceV1Opponent, game, 6, cache))
    assert tuple(map(str, game.fields)) == before


def test_metadata_and_availability_do_not_load_weights():
    cache = Mock(supports=AsyncMock(return_value=True))
    metadata = ReinforceV1Opponent.metadata()
    assert metadata.value == OpponentId.REINFORCE_V1
    assert metadata.category == OpponentCategory.AI
    assert asyncio.run(ReinforceV1Opponent.is_available(Config(3, 3, 6), cache))
    cache.supports.assert_awaited_once_with(OpponentId.REINFORCE_V1, Config(3, 3, 6))
    cache.get.assert_not_called()

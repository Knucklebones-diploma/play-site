from dataclasses import asdict

import numpy as np

from knuclebones_core import Config
from starlette.concurrency import run_in_threadpool

from model_cache import ModelUnavailableError, NpzModelCache
from moving_models import MovingAi, OpponentCategory, OpponentMetadata
from opponent_ids import OpponentId


class ReinforceV1Mover(MovingAi):
    @classmethod
    def metadata(cls) -> OpponentMetadata:
        return OpponentMetadata(
            interface_title="REINFORCE V1",
            value=OpponentId.REINFORCE_V1,
            category=OpponentCategory.AI,
        )

    @classmethod
    async def is_available(cls, config: Config, model_cache: NpzModelCache) -> bool:
        return await model_cache.supports(OpponentId.REINFORCE_V1, config)

    async def move(self, dice: int) -> None:
        available_moves = self.game.available_moves()
        if not available_moves:
            return
        if self.model_cache is None:
            raise ModelUnavailableError("REINFORCE V1 model cache is not configured")
        model = await self.model_cache.get(OpponentId.REINFORCE_V1, self.game.config)
        player_index = self.game.current_player - 1
        action = await run_in_threadpool(
            model.get_action,
            self.game.fields[player_index].to_matrix(),
            self.game.fields[1 - player_index].to_matrix(),
            dice,
            available_moves,
            config=asdict(self.game.config),
            # Weights are shared; the random generator is local to this request.
            rng=np.random.default_rng(),
        )
        self.game.make_move(dice, action)

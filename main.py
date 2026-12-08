from contextlib import AsyncExitStack, asynccontextmanager
import logging
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from knuclebones_ai_play import UnreachablePositionError
from knuclebones_core import Config, Game
from knuclebones_utils import InvalidPositionValuesError
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from typing_extensions import TypedDict

from model_cache import ModelUnavailableError, NpzModelCache, UnsupportedModelConfigError
from model_settings import ModelSettings
from opponent_registry import make_opponent_move, opponents_for_config
from optimal_values_store import OptimalValuesStore
from web_opponents import OpponentCategory

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = ModelSettings.from_env()
    model_cache = NpzModelCache(settings.model_paths, ttl=settings.ttl_seconds)
    async with AsyncExitStack() as cleanup:
        cleanup.push_async_callback(model_cache.close)
        optimal_values = await run_in_threadpool(OptimalValuesStore, settings.optimal_values_path)
        cleanup.push_async_callback(run_in_threadpool, optimal_values.close)
        app.state.model_cache = model_cache
        app.state.optimal_values = optimal_values
        try:
            yield
        finally:
            del app.state.model_cache
            del app.state.optimal_values


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


FieldSize = Annotated[int, Field(gt=0)]
DiceSides = Annotated[int, Field(ge=1, le=6)]


class FieldConfigParams(BaseModel):
    field_columns: FieldSize
    field_rows: FieldSize
    dice_sides: DiceSides

    def to_config(self) -> Config:
        return Config(
            field_columns=self.field_columns,
            field_rows=self.field_rows,
            dice_sides=self.dice_sides,
        )


class OpponentOption(TypedDict):
    interface_title: str
    value: int


class FieldOpponents(TypedDict):
    algorithms: list[OpponentOption]
    ai: list[OpponentOption]


@app.get("/get_field_opponents")
async def get_field_opponents(field: Annotated[FieldConfigParams, Query()], request: Request) -> FieldOpponents:
    algorithms: list[OpponentOption] = []
    ai: list[OpponentOption] = []
    options_by_category = {
        OpponentCategory.ALGORITHMS: algorithms,
        OpponentCategory.AI: ai,
    }
    config = field.to_config()
    model_cache = request.app.state.model_cache
    optimal_values = request.app.state.optimal_values
    for opponent in opponents_for_config(config):
        try:
            if not await opponent.is_available(config, model_cache, optimal_values=optimal_values):
                continue
        except ModelUnavailableError:
            continue
        metadata = opponent.metadata()
        options_by_category[metadata.category].append({
            "interface_title": metadata.interface_title,
            "value": metadata.value,
        })
    return {"algorithms": algorithms, "ai": ai}


class MoveRequest(FieldConfigParams):
    field_columns: FieldSize = 3
    field_rows: FieldSize = 3
    dice_sides: DiceSides = 6
    dice: int
    field1: str
    field2: str


class OpponentMoveRequest(MoveRequest):
    model: int


class PlayerMoveRequest(MoveRequest):
    column: int


def restore_game(move: MoveRequest, config: Config, *, start_player: int) -> Game:
    if not 1 <= move.dice <= config.dice_sides:
        raise HTTPException(status_code=422, detail=f"Dice roll must be between 1 and {config.dice_sides}")

    try:
        return Game.from_field_strs(move.field1, move.field2, start_player=start_player, config=config)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/make_ai_move")
async def make_ai_move(move: Annotated[OpponentMoveRequest, Query()], request: Request):
    config = move.to_config()
    opponent_class = next((opponent for opponent in opponents_for_config(config)
                           if opponent.metadata().value == move.model), None)
    model_cache = request.app.state.model_cache
    optimal_values = request.app.state.optimal_values
    try:
        if opponent_class is None or not await opponent_class.is_available(
            config, model_cache, optimal_values=optimal_values,
        ):
            raise UnsupportedModelConfigError
        game = restore_game(move, config, start_player=1)
        await make_opponent_move(opponent_class, game, move.dice, model_cache, optimal_values=optimal_values)
    except UnsupportedModelConfigError as error:
        raise HTTPException(status_code=400, detail="Opponent is not available for this field configuration") from error
    except UnreachablePositionError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except InvalidPositionValuesError as error:
        logger.exception("Move failed for opponent ID %s", move.model)
        raise HTTPException(status_code=503, detail="Optimal position values could not be loaded") from error
    except ModelUnavailableError as error:
        logger.exception("Move failed for opponent ID %s", move.model)
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "fields": list(map(str, game.fields)),
        "scores": [
            list(map(lambda column: column.score(), game.fields[0].field)),
            list(map(lambda column: column.score(), game.fields[1].field)),
        ],
        "available_moves": game.available_player_moves(2),
        "winner": game.get_winner(),
    }


@app.post("/make_move")
async def make_move(move: PlayerMoveRequest):
    game = restore_game(move, move.to_config(), start_player=2)
    available_moves = game.available_moves()
    if move.column not in available_moves:
        raise HTTPException(
            status_code=400,
            detail="Invalid column"
        )

    game.make_move(move.dice, move.column)

    return {
        "fields": list(map(str, game.fields)),
        "scores": [
            list(map(lambda column: column.score(), game.fields[0].field)),
            list(map(lambda column: column.score(), game.fields[1].field)),
        ],
        "available_moves": game.available_player_moves(2),
        "winner": None,
    }


@app.post("/debug")
async def debug(request: Request):
    return {
        "body": await request.json(),
        "headers": dict(request.headers)
    }

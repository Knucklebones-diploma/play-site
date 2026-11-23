from abc import ABC

from fastapi import FastAPI, Request, HTTPException
from knuclebones_core import PlayerField, Game, Config
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from moving_models import LeftMover, RightMover, RandomMover

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_moving_ai(model: str, game: Game):
    if model == 'left':
        return LeftMover(game)
    elif model == 'right':
        return RightMover(game)
    else:
        return RandomMover(game)


@app.get("/make_ai_move")
async def make_ai_move(dice: int, field1: str, field2: str, model: str):
    config = Config(field_columns=3, field_rows=3, dice_sides=6)
    game = Game.from_field_strs(field1, field2, start_player=1, config=config)

    ai = get_moving_ai(model, game)
    ai.move(dice)

    return {
        "fields": list(map(str, game.fields)),
        "scores": [
            list(map(lambda column: column.score(), game.fields[0].field)),
            list(map(lambda column: column.score(), game.fields[1].field)),
        ],
        "available_moves": game.available_player_moves(2),
        "winner": game.get_winner(),
    }


class MoveRequest(BaseModel):
    dice: int
    column: int
    field1: str
    field2: str


@app.post("/make_move")
async def make_ai_move(move: MoveRequest):
    print(move)
    config = Config(field_columns=3, field_rows=3, dice_sides=6)
    game = Game.from_field_strs(move.field1, move.field2, start_player=2, config=config)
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

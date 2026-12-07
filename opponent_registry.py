from knuclebones_core import Config

from moving_models import LeftMover, MovingAi, RandomMover, RightMover
from reinforce_v1_mover import ReinforceV1Mover


OPPONENTS_BY_CONFIG: dict[Config, list[type[MovingAi]]] = {
    Config(field_columns=3, field_rows=3, dice_sides=6): [LeftMover, RightMover, RandomMover],
    Config(field_columns=2, field_rows=2, dice_sides=6): [LeftMover, RightMover, RandomMover],
}


def opponents_for_config(config: Config) -> list[type[MovingAi]]:
    opponents = OPPONENTS_BY_CONFIG.get(config, [])
    if config.field_columns * config.field_rows > 1 and config.dice_sides >= 2:
        return [*opponents, ReinforceV1Mover]
    return opponents

from knuclebones_core import Config

from moving_models import LeftMover, MovingAi, RandomMover, RightMover
from reinforce_v1_mover import ReinforceV1Mover


OPPONENTS_BY_CONFIG: dict[Config, list[type[MovingAi]]] = {
    Config(field_columns=3, field_rows=3, dice_sides=6): [LeftMover, RightMover, RandomMover, ReinforceV1Mover],
    Config(field_columns=2, field_rows=2, dice_sides=6): [LeftMover, RightMover, RandomMover],
}

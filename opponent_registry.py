from knuclebones_core import Config

from moving_models import LeftMover, MovingAi, RandomMover, RightMover


OPPONENTS_BY_CONFIG: dict[Config, list[type[MovingAi]]] = {
    Config(field_columns=3, field_rows=3, dice_sides=6): [LeftMover, RightMover, RandomMover],
    Config(field_columns=2, field_rows=2, dice_sides=6): [LeftMover, RightMover, RandomMover],
}

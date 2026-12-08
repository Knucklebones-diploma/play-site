from enum import IntEnum


class OpponentId(IntEnum):
    LEFT_MOVER = 1
    RIGHT_MOVER = 2
    RANDOM_MOVER = 3
    REINFORCE_V1 = 4
    REINFORCE_V2 = 5
    GREEDY_MOVER = 6
    OPTIMAL = 7

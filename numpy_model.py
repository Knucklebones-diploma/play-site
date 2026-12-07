"""Standalone REINFORCE V1 inference. Requires only NumPy and the standard library."""

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from types import MappingProxyType
from typing import Self

import numpy as np


FORMAT_VERSION = 2
WEIGHT_NAMES = tuple(f"{kind}_{layer}" for layer in range(3) for kind in ("weight", "bias"))
FORMAT_METADATA = {
    "format_version": FORMAT_VERSION,
    "model_kind": "reinforce_v1",
    "encoding": "row_major_one_hot_with_masks_v2",
    "activation": "relu",
    "weight_layout": "out_in",
    "dtype": "float32",
}
MODEL_FIELDS = ("max_field_columns", "max_field_rows", "max_dice_sides")
GAME_FIELDS = ("field_columns", "field_rows", "dice_sides")


def _has_integer_fields(config, fields: tuple[str, ...]) -> bool:
    return (isinstance(config, Mapping) and set(config) == set(fields)
            and all(type(config[key]) is int for key in fields))


def _validate_model_config(config: Mapping[str, int]) -> None:
    if (not _has_integer_fields(config, MODEL_FIELDS)
            or config["max_field_columns"] <= 0 or config["max_field_rows"] <= 0
            or not 2 <= config["max_dice_sides"] <= 6):
        raise ValueError("model_config must contain positive integer dimensions and max_dice_sides from 2 to 6")


def _validate_supported_configs(configs: Sequence[Mapping[str, int]], model_config: Mapping[str, int]) -> None:
    if not isinstance(configs, Sequence) or not configs:
        raise ValueError("supported_configs must be a nonempty sequence of game configurations")
    seen = set()
    for config in configs:
        if not _has_integer_fields(config, GAME_FIELDS):
            raise ValueError("Each supported config must contain integer field_columns, field_rows and dice_sides")
        columns, rows, sides = (config[key] for key in GAME_FIELDS)
        if (not 1 <= columns <= model_config["max_field_columns"]
                or not 1 <= rows <= model_config["max_field_rows"]
                or columns * rows <= 1
                or not 2 <= sides <= model_config["max_dice_sides"]):
            raise ValueError("Each supported config must fit model_config, with area > 1 and dice_sides >= 2")
        if (columns, rows, sides) in seen:
            raise ValueError("supported_configs must contain unique game configurations")
        seen.add((columns, rows, sides))


def _dimensions(config: Mapping[str, int]) -> tuple[int, int]:
    columns, rows, sides = (config[key] for key in MODEL_FIELDS)
    area = columns * rows
    return 2 * area * (sides + 1) + sides + area + sides, columns


def _open_npz(path: str | Path) -> np.lib.npyio.NpzFile:
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("Expected a REINFORCE V1 NPZ archive, not a single array")
    return archive


def _read_metadata(archive: np.lib.npyio.NpzFile) -> dict:
    if set(archive.files) != {*WEIGHT_NAMES, "metadata"} or len(archive.files) != len(WEIGHT_NAMES) + 1:
        raise ValueError("Invalid REINFORCE V1 NPZ entries")
    encoded = archive["metadata"]
    if not isinstance(encoded, np.ndarray) or encoded.shape != () or encoded.dtype.kind != "U":
        raise ValueError("NPZ metadata must be a Unicode JSON scalar, without pickle")
    try:
        metadata = json.loads(encoded.item())
    except ValueError as error:
        raise ValueError("Invalid REINFORCE V1 NPZ metadata JSON") from error
    if (not isinstance(metadata, dict)
            or set(metadata) != {*FORMAT_METADATA, "model_config", "supported_configs", "state_size", "action_count"}
            or type(metadata["format_version"]) is not int
            or any(metadata[key] != value for key, value in FORMAT_METADATA.items())):
        raise ValueError("Unsupported REINFORCE V1 NPZ format or encoding")
    _validate_model_config(metadata["model_config"])
    if not isinstance(metadata["supported_configs"], list):
        raise ValueError("NPZ supported_configs must be a list")
    _validate_supported_configs(metadata["supported_configs"], metadata["model_config"])
    state_size, action_count = _dimensions(metadata["model_config"])
    if any(type(metadata[key]) is not int or metadata[key] != size
           for key, size in (("state_size", state_size), ("action_count", action_count))):
        raise ValueError("NPZ metadata dimensions do not match model_config")
    return metadata


def _action_indices(valid_actions: Sequence[int], columns: int, *, allow_empty: bool = False) -> np.ndarray:
    actions = np.asarray(valid_actions)
    if actions.ndim == 1 and actions.size == 0 and allow_empty:
        return actions.astype(np.intp, copy=False)
    if (actions.ndim != 1 or actions.size == 0 or actions.dtype.kind not in "iu"
            or np.any(actions < 0) or np.any(actions >= columns) or np.unique(actions).size != actions.size):
        raise ValueError("valid_actions must contain distinct available column indices")
    if any(isinstance(action, (bool, np.bool_)) for action in valid_actions):
        raise ValueError("valid_actions must contain integer column indices, not booleans")
    return actions.astype(np.intp, copy=False)


class NumpyV1Model:
    def __init__(
        self,
        model_config: Mapping[str, int],
        supported_configs: Sequence[Mapping[str, int]],
        weights: Mapping[str, np.ndarray],
        *,
        rng: np.random.Generator | None = None,
    ):
        _validate_model_config(model_config)
        _validate_supported_configs(supported_configs, model_config)
        self.model_config = MappingProxyType(dict(model_config))
        self.supported_configs = tuple(MappingProxyType(dict(config)) for config in supported_configs)
        self.state_size, self.action_count = _dimensions(self.model_config)
        if not isinstance(weights, Mapping) or set(weights) != set(WEIGHT_NAMES):
            raise ValueError("Expected exactly three weight/bias pairs")
        if any(not isinstance(value, np.ndarray) or value.dtype != np.dtype("float32")
               or not np.isfinite(value).all() for value in weights.values()):
            raise ValueError("Weights must be finite float32 arrays")
        shapes = {
            "weight_0": (128, self.state_size), "bias_0": (128,),
            "weight_1": (128, 128), "bias_1": (128,),
            "weight_2": (self.action_count, 128), "bias_2": (self.action_count,),
        }
        if any(weights[key].shape != shape for key, shape in shapes.items()):
            raise ValueError("Weight dimensions do not match model_config or the V1 architecture")
        arrays = {key: np.array(value, copy=True, order="C") for key, value in weights.items()}
        for value in arrays.values():
            value.flags.writeable = False
        self.weights = MappingProxyType(arrays)
        if rng is not None and not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        self._rng = rng if rng is not None else np.random.default_rng()

    @property
    def metadata(self) -> dict:
        return {
            **FORMAT_METADATA,
            "model_config": dict(self.model_config),
            "supported_configs": [dict(config) for config in self.supported_configs],
            "state_size": self.state_size,
            "action_count": self.action_count,
        }

    @classmethod
    def from_npz(cls, path: str | Path, *, rng: np.random.Generator | None = None) -> Self:
        with _open_npz(path) as archive:
            metadata = _read_metadata(archive)
            return cls(metadata["model_config"], metadata["supported_configs"],
                       {key: archive[key] for key in WEIGHT_NAMES}, rng=rng)

    @staticmethod
    def read_metadata(path: str | Path) -> dict:
        with _open_npz(path) as archive:
            return _read_metadata(archive)

    def supports_config(self, config: Mapping[str, int]) -> bool:
        return _has_integer_fields(config, GAME_FIELDS) and config in self.supported_configs

    def encode_position(
        self, own, opponent, dice_roll: int, valid_actions: Sequence[int], *, config: Mapping[str, int],
    ) -> np.ndarray:
        if not self.supports_config(config):
            raise ValueError("Game configuration is not supported by this model")
        columns, rows, sides = (config[key] for key in GAME_FIELDS)
        if (isinstance(dice_roll, (bool, np.bool_)) or not isinstance(dice_roll, (int, np.integer))
                or not 1 <= dice_roll <= sides):
            raise ValueError("dice_roll must be an integer between 1 and dice_sides")
        actions = _action_indices(valid_actions, columns, allow_empty=True)
        max_columns, max_rows, max_sides = (self.model_config[key] for key in MODEL_FIELDS)
        one_hot = np.eye(max_sides + 1, dtype=np.float32)
        fields = []
        for matrix in (own, opponent):
            board = np.asarray(matrix)
            if (board.shape != (rows, columns)
                    or board.dtype.kind not in "iu"
                    or np.any(board < 0) or np.any(board > sides)):
                raise ValueError("Fields must be integer row-major matrices with values from 0 to dice_sides")
            fields.append(board)

        landing_rows = np.count_nonzero(fields[0][:, actions], axis=0)
        if np.any(landing_rows >= rows):
            raise ValueError("valid_actions cannot contain full columns")

        max_area = max_rows * max_columns
        board_size = max_area * (max_sides + 1)
        roll_start = 2 * board_size
        landing_start = roll_start + max_sides
        dice_mask_start = landing_start + max_area
        encoded = np.zeros(self.state_size, dtype=np.float32)
        for index, board in enumerate(fields):
            padded = encoded[index * board_size:(index + 1) * board_size].reshape(max_rows, max_columns, max_sides + 1)
            padded[:rows, :columns] = one_hot[board]
        encoded[roll_start + int(dice_roll) - 1] = 1
        landing = encoded[landing_start:dice_mask_start].reshape(max_rows, max_columns)
        landing[landing_rows, actions] = 1
        encoded[dice_mask_start:dice_mask_start + sides] = 1
        return encoded

    def logits(self, state) -> np.ndarray:
        value = np.asarray(state)
        if (value.ndim not in (1, 2) or value.shape[-1] != self.state_size
                or value.dtype.kind not in "fiu" or not np.isfinite(value).all()):
            raise ValueError(f"Expected finite numeric state with shape ({self.state_size},) or (batch, {self.state_size})")
        with np.errstate(over="ignore", invalid="ignore"):
            value = value.astype(np.float32, copy=False)
            for layer in range(3):
                value = value @ self.weights[f"weight_{layer}"].T + self.weights[f"bias_{layer}"]
                if layer < 2:
                    value = np.maximum(value, 0)
        if not np.isfinite(value).all():
            raise ValueError("Inference produced non-finite logits")
        return value

    def action_probabilities(
        self, state, valid_actions: Sequence[int], *, config: Mapping[str, int],
    ) -> np.ndarray:
        if not self.supports_config(config):
            raise ValueError("Game configuration is not supported by this model")
        actions = _action_indices(valid_actions, config["field_columns"])
        logits = self.logits(state)
        if logits.ndim != 1:
            raise ValueError("Action selection expects one position, not a batch")
        legal = logits[actions].astype(np.float64)
        probabilities = np.exp(legal - legal.max())
        probabilities /= probabilities.sum()
        result = np.zeros(self.action_count, dtype=np.float64)
        result[actions] = probabilities
        return result

    def get_action(
        self, own, opponent, dice_roll: int, valid_actions: Sequence[int],
        *, config: Mapping[str, int], rng: np.random.Generator | None = None,
    ) -> int:
        generator = self._rng if rng is None else rng
        if not isinstance(generator, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        state = self.encode_position(own, opponent, dice_roll, valid_actions, config=config)
        probabilities = self.action_probabilities(state, valid_actions, config=config)
        return int(generator.choice(self.action_count, p=probabilities))
